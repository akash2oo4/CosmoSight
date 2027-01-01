"""Latent Universe & Cross-Modal Retrieval router: Endpoints 6–8.

Route hygiene: ``/api/retrieval/anomalies`` is strictly registered BEFORE
``/api/retrieval/{mode}/{obj_id}`` so FastAPI never routes ``anomalies`` into ``{mode}``.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Path, Query, Request, Response

from backend.schemas import (
    SAFE_ID_PATTERN,
    AnomaliesResponse,
    RetrievalResponse,
    UniverseUmapResponse,
)

router = APIRouter(prefix="/api", tags=["Latent Universe & Retrieval"])


@router.get("/universe/umap", response_model=UniverseUmapResponse)
def get_universe_umap(
    request: Request,
    limit: int = Query(default=5000, ge=1, le=5000),
):
    res = request.app.state.catalog.get_universe_umap(limit=limit)
    if isinstance(res, bytes):
        return Response(content=res, media_type="application/json")
    return res


@router.get("/retrieval/anomalies", response_model=AnomaliesResponse)
def get_retrieval_anomalies(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    return request.app.state.catalog.get_anomalies(limit=limit, offset=offset)


@router.get("/retrieval/{mode}/{obj_id}", response_model=RetrievalResponse)
def retrieve_cross_modal(
    request: Request,
    mode: Literal["image-to-spectrum", "spectrum-to-image", "image-to-image"] = Path(...),
    obj_id: str = Path(..., pattern=SAFE_ID_PATTERN),
    k: int = Query(default=8, ge=1, le=50),
):
    return request.app.state.catalog.retrieve_by_obj_id(mode=mode, obj_id=obj_id, k=k)
