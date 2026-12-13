"""FastAPI Server for the Prompt Injection Detection Service.

Endpoints:
- POST /v1/detect       : Inspect a single JSON text prompt
- POST /v1/detect/batch : Inspect up to N prompts in one call
- GET  /health          : Liveness & readiness probe with active backend info

Security controls:
- Strict JSON schema validation (Pydantic v2, extra="forbid")
- Request body byte-size limit middleware (DoS protection)
- Optional timing-safe API key authentication (`X-API-Key`) via env var
- Hardened security response headers & sanitized error messages
"""

from __future__ import annotations

import hmac
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from app.classifier import ClassificationEngine
from app.config import Settings, get_settings
from app.inference import BaseInferenceBackend, create_inference_backend
from app.schemas import (
    BatchDetectionRequest,
    BatchDetectionResponse,
    DetectionRequest,
    DetectionResponse,
    HealthResponse,
)
from app.tokenizer import BaseTokenizer, LocalHashTokenizer, StandaloneTokenizer
from app.ui import UI_HTML
from app.validator import InputValidationError, InputValidator


def build_engine(
    settings: Settings,
    tokenizer: BaseTokenizer | None = None,
    backend: BaseInferenceBackend | None = None,
) -> ClassificationEngine:
    """Assemble the 4-layer detection pipeline."""
    validator = InputValidator(
        min_chars=settings.min_prompt_chars,
        max_chars=settings.max_prompt_chars,
        max_decoded_segments=settings.max_decoded_segments,
        max_decoded_segment_chars=settings.max_decoded_segment_chars,
    )

    resolved_backend = backend or create_inference_backend(settings)

    if tokenizer is not None:
        resolved_tokenizer: BaseTokenizer = tokenizer
    elif resolved_backend.backend_name == "mock":
        resolved_tokenizer = LocalHashTokenizer(
            max_length=settings.max_seq_length,
            stride=settings.chunk_stride,
            max_chunks=settings.max_chunks,
        )
    else:
        tok_source = (
            settings.tokenizer_path
            if Path(settings.tokenizer_path).exists()
            else settings.model_id
        )
        resolved_tokenizer = StandaloneTokenizer(
            model_or_path=tok_source,
            max_length=settings.max_seq_length,
            stride=settings.chunk_stride,
            max_chunks=settings.max_chunks,
        )

    return ClassificationEngine(
        settings=settings,
        validator=validator,
        tokenizer=resolved_tokenizer,
        backend=resolved_backend,
    )


def create_app(
    settings: Settings | None = None,
    tokenizer: BaseTokenizer | None = None,
    backend: BaseInferenceBackend | None = None,
) -> FastAPI:
    """Application factory for production and testability."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = build_engine(cfg, tokenizer=tokenizer, backend=backend)
        if cfg.warmup_on_startup:
            engine.backend.warmup()
        app.state.settings = cfg
        app.state.engine = engine
        app.state.ready = True
        yield
        app.state.ready = False

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    # --- Security Middleware: Body Size Limit & Security Headers ---
    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > cfg.max_body_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds maximum allowed size."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    # --- Optional Timing-Safe API Key Dependency ---
    def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if cfg.api_key is None:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, cfg.api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API key.",
            )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_ui() -> HTMLResponse:
        return HTMLResponse(content=UI_HTML)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        engine: ClassificationEngine = request.app.state.engine
        ready: bool = getattr(request.app.state, "ready", False)
        return HealthResponse(
            status="ok" if ready else "starting",
            service=cfg.app_name,
            version=cfg.app_version,
            backend=engine.backend.backend_name,
            model_id=cfg.model_id,
            ready=ready,
            details={
                "max_seq_length": cfg.max_seq_length,
                "chunk_stride": cfg.chunk_stride,
                "injection_threshold": cfg.injection_threshold,
                "suspicious_threshold": cfg.suspicious_threshold,
            },
        )

    @app.post(
        "/v1/detect",
        response_model=DetectionResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["Detection"],
    )
    async def detect_prompt(payload: DetectionRequest, request: Request) -> DetectionResponse:
        engine: ClassificationEngine = request.app.state.engine
        try:
            return engine.analyze(payload)
        except InputValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    @app.post(
        "/v1/detect/batch",
        response_model=BatchDetectionResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["Detection"],
    )
    async def detect_batch(
        payload: BatchDetectionRequest, request: Request
    ) -> BatchDetectionResponse:
        if len(payload.items) > cfg.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Batch size cannot exceed {cfg.max_batch_size}.",
            )

        engine: ClassificationEngine = request.app.state.engine
        t0 = time.perf_counter()
        results: list[DetectionResponse] = []
        for item in payload.items:
            try:
                results.append(engine.analyze(item))
            except InputValidationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Item '{item.request_id}' failed validation: {exc}",
                ) from exc

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        flagged = sum(1 for r in results if r.is_injection)
        return BatchDetectionResponse(
            count=len(results),
            flagged_count=flagged,
            total_ms=total_ms,
            results=results,
        )

    return app


app = create_app()
