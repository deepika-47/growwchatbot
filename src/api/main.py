from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.config import get_settings
from src.errors import AppError, CorpusError
from src.logging import configure_logging, log_event
from src.rag.pipeline import RAGPipeline

logger = logging.getLogger("src.api.main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.settings = settings
    app.state.ready = False
    app.state.chunk_count = 0
    app.state.index_stats = None
    app.state.started_at = time.monotonic()
    log_event(logger, "startup", model=settings.groq_model)
    try:
        try:
            precomputed = Path(settings.precomputed_chunks_path)
            if settings.use_chroma and Path(settings.chroma_dir).exists():
                from src.ingest.index import Indexer

                stats = Indexer(settings).stats()
                app.state.ready = stats.count > 0
                app.state.chunk_count = stats.count
                app.state.index_stats = stats
                log_event(
                    logger,
                    "index_ready" if app.state.ready else "index_empty",
                    status=stats.count,
                )
            elif precomputed.is_file():
                import json

                payload = json.loads(precomputed.read_text(encoding="utf-8"))
                count = int(payload.get("count") or len(payload.get("chunks", [])) or 0)
                app.state.ready = count > 0
                app.state.chunk_count = count
                app.state.index_stats = {"source": "precomputed", "count": count}
                log_event(
                    logger,
                    "index_ready" if app.state.ready else "index_empty",
                    status=count,
                )
            else:
                app.state.ready = False
                app.state.chunk_count = 0
                app.state.index_stats = None
                log_event(logger, "index_empty", status=0)
        except (CorpusError, OSError, ValueError) as exc:
            app.state.ready = False
            log_event(logger, "index_unavailable", level=logging.WARNING)
            logger.debug("index unavailable: %s", exc)
        yield
    finally:
        log_event(logger, "shutdown")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Groww MF FAQ Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.ready = False
    app.state.started_at = time.monotonic()
    app.state.chunk_count = 0
    app.state.pipeline = RAGPipeline(settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)

    web_dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    if (web_dist / "index.html").is_file():
        assets = web_dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404)
            candidate = (web_dist / full_path).resolve()
            try:
                candidate.relative_to(web_dist.resolve())
            except ValueError as exc:
                raise HTTPException(status_code=404) from exc
            if candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(web_dist / "index.html")

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        log_event(logger, "request_error", status=exc.code)
        return JSONResponse(
            status_code=exc.http_status,
            content={"type": "error", **exc.to_dict()},
        )

    return app


app = create_app()
