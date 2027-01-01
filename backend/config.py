"""Backend configuration and uniform API error definitions for CosmoSight.

Zero imports from ``dl/`` or heavy scientific libraries (PyTorch, Astropy, Pandas, SciPy).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_artifacts_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data_artifacts"


def _default_ort_threads() -> int:
    return min(4, max(1, (os.cpu_count() or 2) // 2))


class APIError(Exception):
    """Structured domain exception rendered into CosmoSight's uniform JSON error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        detail: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.detail = detail if detail is not None else {}
        self.headers = headers


class Settings(BaseSettings):
    """Runtime settings populated from ``COSMOSIGHT_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="COSMOSIGHT_",
        env_file=".env",
        extra="ignore",
    )

    version: str = "1.0.0"
    artifacts_dir: Path = Field(default_factory=_default_artifacts_dir)
    ort_threads: int = Field(default_factory=_default_ort_threads, ge=1, le=16)
    duckdb_mem_mb: int = Field(default=128, ge=16, le=512)
    rss_limit_mb: int = Field(default=450, ge=256, le=4096)
    max_upload_bytes: int = Field(default=5_242_880, ge=1024, le=20_971_520)
    max_inflight_uploads: int = Field(default=2, ge=1, le=8)
    upload_semaphore_timeout_s: float = Field(default=2.0, gt=0.0, le=30.0)
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cors_origin_regex: str = (
        r"^https://([a-z0-9-]+--[a-z0-9-]+\.[a-z0-9-]+\.hosted\.app"
        r"|[a-z0-9-]+\.(web\.app|firebaseapp\.com|run\.app)"
        r"|cosmosight(-[a-z0-9-]+)?\.vercel\.app)$"
    )
    verify_manifest: bool = False

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def models_onnx_dir(self) -> Path:
        return self.artifacts_dir / "models_onnx"

    @property
    def catalog_dir(self) -> Path:
        return self.artifacts_dir / "catalog"

    @property
    def benchmarks_dir(self) -> Path:
        return self.artifacts_dir / "benchmarks"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings instance (call ``cache_clear()`` in tests if env mutates)."""
    return Settings()
