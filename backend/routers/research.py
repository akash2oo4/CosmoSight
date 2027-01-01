"""DL Research Lab router: Endpoint 12 (validated dl_metrics.json benchmarks)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import ResearchBenchmarksResponse

router = APIRouter(prefix="/api/research", tags=["Research Lab"])


@router.get("/benchmarks", response_model=ResearchBenchmarksResponse)
def get_research_benchmarks(request: Request):
    return request.app.state.catalog.get_research_benchmarks()
