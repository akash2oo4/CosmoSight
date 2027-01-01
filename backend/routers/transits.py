"""Exoplanet Transits router: Endpoints 9–11 (catalog list, live CSV upload, star detail).

Route hygiene: ``POST /api/transits/infer-upload`` is strictly registered BEFORE
``GET /api/transits/{star_id}``.
"""

from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, File, Form, Path, Query, Request, UploadFile

from backend.config import APIError
from backend.preprocessing import preprocess_lightcurve_csv, read_upload_bounded
from backend.schemas import (
    SAFE_ID_PATTERN,
    TransitDetailResponse,
    TransitInferUploadResponse,
    TransitsListResponse,
)

router = APIRouter(prefix="/api/transits", tags=["Exoplanet Transits"])


@router.get("", response_model=TransitsListResponse)
def list_transits(
    request: Request,
    label: str | None = Query(default=None),
    mission: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=300, ge=1, le=500),
):
    return request.app.state.catalog.list_transits(
        label=label, mission=mission, search=search, limit=limit
    )


@router.post("/infer-upload", response_model=TransitInferUploadResponse)
async def infer_transit_upload(
    request: Request,
    file: UploadFile = File(...),
    period_days: float | None = Form(default=None, gt=0.0),
    t0_days: float | None = Form(default=None),
    duration_hours: float | None = Form(default=None, gt=0.0),
):
    settings = request.app.state.settings
    sem: asyncio.Semaphore = request.app.state.upload_semaphore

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
        onnx_mgr = request.app.state.onnx

        def _run_transit_cpu() -> dict:
            t0 = time.perf_counter()
            pre = preprocess_lightcurve_csv(
                payload=payload,
                cfg=cfg,
                period_days=period_days,
                t0_days=t0_days,
                duration_hours=duration_hours,
            )
            parse_ms = (time.perf_counter() - t0) * 1000.0
            return onnx_mgr.infer_lightcurve(pre=pre, parse_and_bin_ms=parse_ms)

        return await asyncio.to_thread(_run_transit_cpu)
    finally:
        sem.release()


@router.get("/{star_id}", response_model=TransitDetailResponse)
def get_transit_detail(
    request: Request,
    star_id: str = Path(..., pattern=SAFE_ID_PATTERN),
):
    return request.app.state.catalog.get_transit_detail(star_id=star_id)
