"""FastAPI application for the Machine Learning Essentials grounded RAG chatbot."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import Settings, get_settings
from src.ingest.pdf_extractor import PDFUnreadableError
from src.llm.gemini_client import GeminiClient, LLMUpstreamError, MissingAPIKeyError
from src.qa.pipeline import QAPipeline
from src.retrieval.hybrid_store import HybridStore
from src.schemas import (
    AskDetailResponse,
    AskRequest,
    AskResponse,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
)

logger = logging.getLogger("niduslab.api")

ASSET_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.png$")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class _SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window rate limiter (requests per 60s)."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        """Return True if request is within quota, False if rate-limited."""
        if self.max_requests <= 0:
            return False
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_requests:
                return False
            self._timestamps.append(now)
            return True


def _get_request_id(request: Request) -> str:
    """Return existing request_id on request.state or generate a fallback."""
    req_id = getattr(request.state, "request_id", None)
    if isinstance(req_id, str) and req_id:
        return req_id
    return f"req_{uuid.uuid4().hex[:12]}"


def _error_response(
    status_code: int,
    detail: str,
    error_code: ErrorCode,
    request_id: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a structured ErrorResponse JSONResponse without leaking secrets."""
    payload = ErrorResponse(
        detail=detail,
        error_code=error_code,
        request_id=request_id,
    ).model_dump()
    return JSONResponse(status_code=status_code, content=payload, headers=headers or {})


def _set_telemetry_headers(response: Response, detail: AskDetailResponse) -> None:
    """Attach non-invasive latency and token telemetry headers."""
    t = detail.telemetry
    response.headers["X-Request-ID"] = t.request_id
    response.headers["X-Latency-Ms"] = str(t.latency_ms)
    response.headers["X-LLM-Calls"] = str(t.llm_calls)
    response.headers["X-Prompt-Tokens"] = str(t.prompt_tokens)
    response.headers["X-Completion-Tokens"] = str(t.completion_tokens)


def _execute_qa(request: Request, response: Response, payload: AskRequest) -> AskDetailResponse:
    """Validate runtime readiness, enforce rate limit, and run QA pipeline."""
    req_id = _get_request_id(request)
    state = request.app.state
    if not state.pdf_loaded or state.store is None:
        raise PDFUnreadableError(
            "Textbook PDF or hybrid index is unavailable. Run `uv run python -m tools.build_index`."
        )
    if state.pipeline is None:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is not set in .env. Add a valid key and restart the server."
        )
    if not state.rate_limiter.allow():
        raise _RateLimitExceededError()

    detail = state.pipeline.answer_question(payload.question, request_id=req_id)
    _set_telemetry_headers(response, detail)
    return detail


class _RateLimitExceededError(RuntimeError):
    """Internal signal for 429 sliding-window rate limit."""


def create_app(
    settings: Settings | None = None,
    store: HybridStore | None = None,
    pipeline: QAPipeline | None = None,
    rate_limit_rpm: int = 30,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        cfg = settings or get_settings()
        pdf_path = cfg.resolve_pdf_path()
        pdf_loaded = pdf_path.exists() and pdf_path.is_file()

        loaded_store = store
        if loaded_store is None:
            try:
                loaded_store = HybridStore.load(Path(cfg.index_dir))
            except (
                FileNotFoundError,
                ValueError,
                json.JSONDecodeError,
                RuntimeError,
                OSError,
            ) as exc:
                logger.warning(
                    json.dumps(
                        {
                            "event": "index_load_skipped",
                            "reason": type(exc).__name__,
                        }
                    )
                )
                loaded_store = None

        chunks = loaded_store.chunks if loaded_store is not None else []
        tables_count = len({c.label for c in chunks if c.type == "table" and c.label})
        figures_count = len({c.label for c in chunks if c.type == "figure" and c.label})

        active_pipeline = pipeline
        if active_pipeline is None and loaded_store is not None and cfg.gemini_api_key.strip():
            client = GeminiClient(
                api_key=cfg.gemini_api_key,
                model=cfg.gemini_model,
                embedding_model=cfg.gemini_embedding_model,
            )
            active_pipeline = QAPipeline(store=loaded_store, llm_client=client)

        app_instance.state.settings = cfg
        app_instance.state.pdf_loaded = pdf_loaded
        app_instance.state.store = loaded_store
        app_instance.state.pipeline = active_pipeline
        app_instance.state.chunks_indexed = len(chunks)
        app_instance.state.tables_count = tables_count
        app_instance.state.figures_count = figures_count
        app_instance.state.rate_limiter = _SlidingWindowLimiter(max_requests=rate_limit_rpm)
        yield

    app_instance = FastAPI(
        title="Machine Learning Essentials RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app_instance.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers.setdefault("X-Request-ID", req_id)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app_instance.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        req_id = _get_request_id(request)
        errors = exc.errors()
        if any(err.get("type") == "json_invalid" for err in errors):
            return _error_response(
                400,
                "Request body must be valid JSON.",
                "INVALID_JSON",
                req_id,
            )
        msg = "Question must not be empty or whitespace-only."
        if errors:
            raw_msg = str(errors[0].get("msg", msg))
            msg = raw_msg.removeprefix("Value error, ").strip() or msg
        return _error_response(422, msg, "EMPTY_QUESTION", req_id)

    @app_instance.exception_handler(MissingAPIKeyError)
    async def missing_key_handler(request: Request, exc: MissingAPIKeyError):
        return _error_response(503, str(exc), "MISSING_API_KEY", _get_request_id(request))

    @app_instance.exception_handler(PDFUnreadableError)
    async def pdf_unreadable_handler(request: Request, exc: PDFUnreadableError):
        return _error_response(503, str(exc), "PDF_UNREADABLE", _get_request_id(request))

    @app_instance.exception_handler(_RateLimitExceededError)
    async def rate_limit_handler(request: Request, _exc: _RateLimitExceededError):
        return _error_response(
            429,
            "Rate limit exceeded. Wait a few seconds and retry.",
            "LLM_UPSTREAM_ERROR",
            _get_request_id(request),
            headers={"Retry-After": "5"},
        )

    @app_instance.exception_handler(LLMUpstreamError)
    async def upstream_error_handler(request: Request, exc: LLMUpstreamError):
        return _error_response(503, str(exc), "LLM_UPSTREAM_ERROR", _get_request_id(request))

    @app_instance.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        req_id = _get_request_id(request)
        logger.error(
            json.dumps(
                {
                    "event": "unhandled_api_error",
                    "request_id": req_id,
                    "error_type": type(exc).__name__,
                }
            )
        )
        return _error_response(
            500,
            "An internal server error occurred while processing the request.",
            "INTERNAL_ERROR",
            req_id,
        )

    @app_instance.get("/healthz", response_model=HealthResponse)
    def healthz(request: Request) -> JSONResponse:
        state = request.app.state
        cfg: Settings = state.settings
        is_ready = bool(state.pdf_loaded and state.store is not None)
        payload = HealthResponse(
            status="ok" if is_ready else "degraded",
            pdf_loaded=bool(state.pdf_loaded),
            chunks_indexed=int(state.chunks_indexed),
            tables_count=int(state.tables_count),
            figures_count=int(state.figures_count),
            api_key_configured=bool(cfg.gemini_api_key.strip() or state.pipeline is not None),
        )
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content=payload.model_dump(),
        )

    @app_instance.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request, response: Response) -> AskResponse:
        detail = _execute_qa(request, response, payload)
        return AskResponse(answer=detail.answer, sources=detail.sources)

    @app_instance.post("/api/ask-detail", response_model=AskDetailResponse)
    def ask_detail(
        payload: AskRequest,
        request: Request,
        response: Response,
    ) -> AskDetailResponse:
        return _execute_qa(request, response, payload)

    @app_instance.get("/api/assets/{category}/{filename}")
    def get_asset(
        category: Literal["figures", "tables"],
        filename: str,
        request: Request,
    ) -> FileResponse:
        if ".." in filename or not ASSET_FILENAME_RE.fullmatch(filename):
            raise HTTPException(status_code=400, detail="Invalid asset filename.")

        cfg: Settings = request.app.state.settings
        base_dir = Path(
            cfg.figures_image_dir if category == "figures" else cfg.tables_image_dir
        ).resolve()
        target = (base_dir / filename).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")

        return FileResponse(
            path=target,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    if STATIC_DIR.is_dir():
        app_instance.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app_instance.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Study Desk UI not found.")
        return FileResponse(
            path=index_path,
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )

    return app_instance


app = create_app()
