"""Sky Explorer router: Endpoints 2–5 (field, object detail, WebP cutouts, live galaxy upload)."""

from __future__ import annotations

import asyncio
import time
from typing import Literal

from fastapi import APIRouter, File, Form, Path, Query, Request, Response, UploadFile

from backend.config import APIError
from backend.preprocessing import preprocess_galaxy_upload, read_upload_bounded
from backend.schemas import (
    SAFE_ID_PATTERN,
    GalaxyDetailResponse,
    SkyFieldResponse,
    SkyInferUploadResponse,
)

router = APIRouter(prefix="/api/sky", tags=["Sky Explorer"])


@router.get("/field", response_model=SkyFieldResponse)
def get_sky_field(
    request: Request,
    morphology: int | None = Query(default=None, ge=0, le=9),
    z_min: float | None = Query(default=None, ge=0.0, le=5.0),
    z_max: float | None = Query(default=None, ge=0.0, le=5.0),
    min_anomaly: float | None = Query(default=None),
    limit: int = Query(default=5000, ge=1, le=5000),
):
    if z_min is not None and z_max is not None and z_min > z_max:
        raise APIError(
            status_code=422,
            code="INVALID_REDSHIFT_RANGE",
            message="Query parameter z_min must be less than or equal to z_max.",
            detail={"z_min": z_min, "z_max": z_max},
        )
    res = request.app.state.catalog.get_sky_field(
        morphology=morphology,
        z_min=z_min,
        z_max=z_max,
        min_anomaly=min_anomaly,
        limit=limit,
    )
    if isinstance(res, bytes):
        return Response(content=res, media_type="application/json")
    return res


@router.get("/object/{obj_id}", response_model=GalaxyDetailResponse)
def get_sky_object(
    request: Request,
    obj_id: str = Path(..., pattern=SAFE_ID_PATTERN),
    max_neighbors: int = Query(default=10, ge=1, le=25),
):
    return request.app.state.catalog.get_sky_object(obj_id=obj_id, max_neighbors=max_neighbors)


@router.get("/cutout/{obj_id}/{variant}")
def get_sky_cutout(
    request: Request,
    obj_id: str = Path(..., pattern=SAFE_ID_PATTERN),
    variant: Literal["raw", "denoised"] = Path(...),
):
    webp_bytes = request.app.state.catalog.get_cutout_webp(obj_id=obj_id, variant=variant)
    return Response(
        content=webp_bytes,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400, immutable"},
    )


@router.post("/infer-upload", response_model=SkyInferUploadResponse)
async def infer_sky_upload(
    request: Request,
    file: UploadFile = File(...),
    include_denoise: bool = Form(default=True),
    top_k_spectra: int = Form(default=5, ge=1, le=12),
):
    settings = request.app.state.settings
    sem: asyncio.Semaphore = request.app.state.upload_semaphore

    # Acquire bounded inflight upload slot BEFORE buffering bytes into memory
    try:
        await asyncio.wait_for(sem.acquire(), timeout=settings.upload_semaphore_timeout_s)
    except asyncio.TimeoutError as exc:
        raise APIError(
            status_code=503,
            code="SERVER_BUSY",
            message="Inference server is currently busy with concurrent uploads. Retry shortly.",
            detail={"max_inflight_uploads": settings.max_inflight_uploads},
            headers={"Retry-After": "1"},
        ) from exc

    try:
        payload = await read_upload_bounded(file, max_bytes=settings.max_upload_bytes)
        cfg = request.app.state.preprocess_config
        catalog = request.app.state.catalog
        onnx_mgr = request.app.state.onnx

        def _run_cpu_pipeline() -> dict:
            t0 = time.perf_counter()
            pre = preprocess_galaxy_upload(
                payload, cfg=cfg, max_upload_bytes=settings.max_upload_bytes
            )
            pre_ms = (time.perf_counter() - t0) * 1000.0
            return onnx_mgr.infer_galaxy(
                pre=pre,
                catalog=catalog,
                preprocess_ms=pre_ms,
                include_denoise=include_denoise,
                top_k_spectra=top_k_spectra,
            )

        return await asyncio.to_thread(_run_cpu_pipeline)
    finally:
        sem.release()
