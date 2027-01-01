"""Phase 0 environment, dependency parity, and configuration smoke tests."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from dl import config


@pytest.mark.unit
def test_python_312_runtime_and_zero_local_torch() -> None:
    """Local laptop venv must run Python 3.12 with zero PyTorch installed."""
    assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"
    assert importlib.util.find_spec("torch") is None, "PyTorch must not be installed locally"


@pytest.mark.unit
def test_core_serving_and_dev_imports() -> None:
    """Verify pinned serving and Phase 1 test dependencies import cleanly."""
    import astropy_healpix  # noqa: F401
    import duckdb  # noqa: F401
    import fastapi  # noqa: F401
    import numpy  # noqa: F401
    import onnxruntime
    import PIL  # noqa: F401
    import psutil  # noqa: F401
    import pydantic_settings  # noqa: F401

    assert onnxruntime.__version__ == config.PINNED_ONNXRUNTIME_VERSION


@pytest.mark.unit
def test_onnxruntime_exact_pin_parity_across_local_and_colab() -> None:
    """requirements-local.txt and requirements-colab.txt must pin identical onnxruntime."""
    local_req = (config.PROJECT_ROOT / "requirements-local.txt").read_text(encoding="utf-8")
    colab_req = (config.PROJECT_ROOT / "requirements-colab.txt").read_text(encoding="utf-8")

    local_match = re.search(r"^onnxruntime==([^\s#]+)", local_req, flags=re.MULTILINE)
    colab_match = re.search(r"^onnxruntime==([^\s#]+)", colab_req, flags=re.MULTILINE)

    assert local_match is not None, "onnxruntime exact pin missing in requirements-local.txt"
    assert colab_match is not None, "onnxruntime exact pin missing in requirements-colab.txt"
    assert local_match.group(1) == colab_match.group(1) == config.PINNED_ONNXRUNTIME_VERSION


@pytest.mark.unit
def test_healpix_tile_splits_are_disjoint_and_sized() -> None:
    """All 5 Order-4 HEALPix tile blocks must be pairwise disjoint with exact counts."""
    groups = [
        ("train", config.TRAIN_HEALPIX_TILES, 14),
        ("guard_tv", config.GUARD_BAND_TRAIN_VAL_TILES, 4),
        ("val", config.VAL_HEALPIX_TILES, 3),
        ("guard_vt", config.GUARD_BAND_VAL_TEST_TILES, 4),
        ("test", config.TEST_HEALPIX_TILES, 3),
    ]
    seen: set[int] = set()
    for name, tiles, expected_len in groups:
        assert len(tiles) == expected_len, f"{name} expected {expected_len} tiles"
        assert len(set(tiles)) == expected_len, f"{name} contains duplicate tile IDs"
        overlap = seen.intersection(tiles)
        assert not overlap, f"{name} overlaps earlier HEALPix block: {overlap}"
        seen.update(tiles)

    assert config.SHOWCASE_TEST_TILE in config.TEST_HEALPIX_TILES
    assert len(seen) == 28


@pytest.mark.unit
def test_headless_work_dir_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """COSMOSIGHT_WORK_DIR controls headless colab-mcp working directories."""
    monkeypatch.delenv("COSMOSIGHT_WORK_DIR", raising=False)
    assert config.get_work_dir() == Path(config.DEFAULT_COLAB_WORK_DIR)

    custom = tmp_path / "mcp_work"
    monkeypatch.setenv("COSMOSIGHT_WORK_DIR", str(custom))
    assert config.get_work_dir() == custom
    subdirs = config.get_work_subdirs()
    assert subdirs["curated"] == custom / "curated"
    assert subdirs["checkpoints"] == custom / "checkpoints"


@pytest.mark.unit
def test_canonical_constants_and_runtime_defaults() -> None:
    """Check physics constants, 7 vacuum lines, and runtime export defaults."""
    assert len(config.GZ10_CLASS_NAMES) == 10
    assert len(config.LC_CLASS_NAMES) == 3
    assert len(config.REST_SPECTRAL_LINES_VAC_A) == 7
    assert config.REST_SPECTRAL_LINES_VAC_A["Halpha"] == pytest.approx(6564.61)
    assert config.Z_GRID_BINS == 240
    assert config.Z_GRID_DZ == pytest.approx(0.45 / 240)
    assert len(config.SERVING_ONNX_MODELS) == 6

    defaults = config.build_preprocess_config_defaults()
    assert defaults["onnxruntime_version"] == config.PINNED_ONNXRUNTIME_VERSION
    assert defaults["onnx_opset_version"] == 18
    assert defaults["spectrum"]["num_bins"] == 1024
