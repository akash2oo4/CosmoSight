"""CosmoSight FastAPI application entrypoint (Pure ONNX Runtime CPU + DuckDB).

Thread discipline: sets ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``, and
``MKL_NUM_THREADS`` via ``os.environ.setdefault`` BEFORE importing NumPy or ONNX Runtime,
so Docker overrides (e.g. ``2 / 1 / 1`` on 2-vCPU Hugging Face Spaces) are always respected.
"""

from __future__ import annotations

import os

# Must execute before numpy / onnxruntime / duckdb initialize BLAS/OpenMP thread pools
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.catalog_store import CatalogStore
from backend.config import APIError, Settings, get_settings
from backend.onnx_engine import ONNXModelManager, get_process_rss_mb
from backend.preprocessing import load_preprocess_config
from backend.routers import research, retrieval, sky, transits
from backend.schemas import HealthResponse


def _error_response(
    status_code: int,
    code: str,
    message: str,
    detail: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "detail": detail if detail is not None else {},
            }
        },
        headers=headers,
    )


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Construct and configure the CosmoSight FastAPI application."""
    cfg_settings = settings_override if settings_override is not None else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg_settings
        app.state.started_at = time.monotonic()
        app.state.preprocess_config = load_preprocess_config(cfg_settings.artifacts_dir)
        app.state.catalog = CatalogStore(cfg_settings, app.state.preprocess_config)
        app.state.onnx = ONNXModelManager(cfg_settings, app.state.preprocess_config)
        app.state.upload_semaphore = asyncio.Semaphore(cfg_settings.max_inflight_uploads)
        try:
            yield
        finally:
            app.state.catalog.close()

    app = FastAPI(
        title="CosmoSight Observatory API",
        version=cfg_settings.version,
        description="Pure ONNX Runtime CPU & DuckDB multimodal astrophysics serving API.",
        lifespan=lifespan,
    )

    # 1. Inner Content-Length pre-check & catch-all 500 JSON guard.
    #    Registered BEFORE CORSMiddleware so CORSMiddleware wraps it on the outside,
    #    guaranteeing CORS headers are ALWAYS preserved even on unhandled 500 errors.
    @app.middleware("http")
    async def _guard_upload_length_and_unhandled_errors(request: Request, call_next):
        if request.method == "POST":
            cl_raw = request.headers.get("content-length")
            if cl_raw is not None:
                try:
                    cl_val = int(cl_raw)
                except ValueError:
                    return _error_response(400, "INVALID_CONTENT_LENGTH", "Malformed Content-Length header.")
                # Allow 64 KiB multipart boundary/form-field overhead; exact file payload
                # limit (<= max_upload_bytes) is enforced strictly during streaming read.
                if cl_val > cfg_settings.max_upload_bytes + 65536:
                    return _error_response(
                        413,
                        "FILE_TOO_LARGE",
                        f"Request body ({cl_val:,} bytes) exceeds the {cfg_settings.max_upload_bytes:,}-byte upload limit.",
                        {"max_bytes": cfg_settings.max_upload_bytes, "received_bytes": cl_val},
                    )
        try:
            return await call_next(request)
        except APIError as exc:
            return _error_response(exc.status_code, exc.code, exc.message, exc.detail, headers=exc.headers)
        except Exception as exc:
            return _error_response(
                500,
                "INTERNAL_ERROR",
                "An unexpected internal server error occurred.",
                {"exception_type": type(exc).__name__},
            )

    # 2. Outer CORS middleware (runs around the inner error guard above)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg_settings.cors_origins_list,
        allow_origin_regex=cfg_settings.cors_origin_regex or None,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
        allow_credentials=False,
        max_age=600,
    )

    # 3. Structured exception handlers matching uniform error envelope
    @app.exception_handler(APIError)
    async def _handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message, exc.detail, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "VALIDATION_ERROR",
            "Request parameter or payload validation failed.",
            {"errors": exc.errors()},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else f"HTTP_{exc.status_code}"
        return _error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _handle_unexpected_exception(_request: Request, exc: Exception) -> JSONResponse:
        return _error_response(
            500,
            "INTERNAL_ERROR",
            "An unexpected internal server error occurred.",
            {"exception_type": type(exc).__name__},
        )

    # 4. Endpoint 1: GET /health
    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request, strict: bool = Query(default=False)):
        cat: CatalogStore = request.app.state.catalog
        onnx_mgr: ONNXModelManager = request.app.state.onnx
        st: Settings = request.app.state.settings

        all_models_ok = bool(onnx_mgr.available_models) and all(onnx_mgr.available_models.values())
        all_tables_ok = bool(cat.available_tables) and all(cat.available_tables.values())
        all_emb_ok = cat.embeddings_img is not None and cat.embeddings_spec is not None
        benchmarks_ok = cat._cached_benchmarks is not None
        is_ok = all_models_ok and all_tables_ok and all_emb_ok and benchmarks_ok and cat.manifest_ok

        if strict and not is_ok:
            missing: list[str] = []
            for k, ok in onnx_mgr.available_models.items():
                if not ok:
                    missing.append(f"models_onnx/{onnx_mgr._model_files[k]}")
            for t, ok in cat.available_tables.items():
                if not ok:
                    missing.append(f"catalog/{t}.parquet")
            if cat.embeddings_img is None:
                missing.append("catalog/embeddings_img.npy")
            if cat.embeddings_spec is None:
                missing.append("catalog/embeddings_spec.npy")
            if not benchmarks_ok:
                missing.append("benchmarks/dl_metrics.json")
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message="Observatory serving artifacts are incomplete or failed manifest verification.",
                detail={"missing_artifacts": missing},
            )

        return {
            "status": "ok" if is_ok else "degraded",
            "version": st.version,
            "rss_mb": get_process_rss_mb(),
            "rss_limit_mb": st.rss_limit_mb,
            "ort_threads": st.ort_threads,
            "loaded_sessions": onnx_mgr.loaded_session_keys,
            "available_models": onnx_mgr.available_models,
            "catalog_counts": cat.catalog_counts,
            "uptime_seconds": round(time.monotonic() - request.app.state.started_at, 2),
        }

    # 5. Mount all 4 domain routers
    app.include_router(sky.router)
    app.include_router(retrieval.router)
    app.include_router(transits.router)
    app.include_router(research.router)
    return app


app = create_app()
