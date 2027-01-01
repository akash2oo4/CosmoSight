"""Single source of truth for CosmoSight paths, datasets, astrophysics constants,
HEALPix anti-leakage splits, and ONNX serving contracts.

Design invariants:
- Must never import ``torch`` at module import time so local laptop tooling and
  unit tests stay lightweight and PyTorch-free.
- Supports headless ``colab-mcp`` execution via ``COSMOSIGHT_WORK_DIR``
  (defaulting to ``/content/cosmosight_work``) without blocking on
  ``google.colab.drive.mount()`` or ``google.colab.userdata``.
- Phase 3 exports runtime constants into ``data_artifacts/models_onnx/preprocess_config.json``
  so ``backend/`` never needs to import ``dl`` at serving time.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Final

import numpy as np

# ---------------------------------------------------------------------------
# Workspace, Artifacts & Headless Colab / colab-mcp Runtime Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_ARTIFACTS_DIR: Final[Path] = Path(
    os.environ.get("COSMOSIGHT_ARTIFACTS_DIR", str(PROJECT_ROOT / "data_artifacts"))
)
MODELS_ONNX_DIR: Final[Path] = DATA_ARTIFACTS_DIR / "models_onnx"
CATALOG_DIR: Final[Path] = DATA_ARTIFACTS_DIR / "catalog"
BENCHMARKS_DIR: Final[Path] = DATA_ARTIFACTS_DIR / "benchmarks"

# Configurable working root for headless colab-mcp CLI runs (no drive.mount() lock-in).
# Interactive browser notebooks may optionally mount Google Drive and export
# COSMOSIGHT_WORK_DIR=/content/drive/MyDrive/CosmoSight before invoking CLI modules.
DEFAULT_COLAB_WORK_DIR: Final[str] = "/content/cosmosight_work"
COLAB_DRIVE_ROOT: Final[Path] = Path(
    os.environ.get("COSMOSIGHT_DRIVE_ROOT", "/content/drive/MyDrive/CosmoSight")
)

# Optional Hugging Face Hub repository identifiers (tokens read solely from env)
HF_TOKEN_ENV_VAR: Final[str] = "HF_TOKEN"
HF_ARTIFACTS_REPO_ENV_VAR: Final[str] = "COSMOSIGHT_HF_DATASET_REPO"
HF_CHECKPOINT_REPO_ENV_VAR: Final[str] = "COSMOSIGHT_HF_CHECKPOINT_REPO"


def get_work_dir(override: str | Path | None = None) -> Path:
    """Resolve the active curation/training working directory dynamically.

    Precedence: explicit ``override`` -> ``COSMOSIGHT_WORK_DIR`` env var ->
    ``/content/cosmosight_work``.
    """
    if override is not None:
        return Path(override)
    return Path(os.environ.get("COSMOSIGHT_WORK_DIR", DEFAULT_COLAB_WORK_DIR))


def get_work_subdirs(override: str | Path | None = None) -> dict[str, Path]:
    """Return standard subdirectories inside the active working directory."""
    root = get_work_dir(override)
    return {
        "root": root,
        "curated": root / "curated",
        "checkpoints": root / "checkpoints",
        "cache": root / "cache",
        "benchmarks": root / "benchmarks",
        "exports_raw": root / "exports_raw",
    }


def get_hf_token() -> str | None:
    """Read optional Hugging Face auth token from environment without printing it."""
    token = os.environ.get(HF_TOKEN_ENV_VAR, "").strip()
    return token or None


# ---------------------------------------------------------------------------
# Reproducibility & Runtime Parity Pins
# ---------------------------------------------------------------------------
SEED: Final[int] = 42
ENSEMBLE_SEEDS: Final[tuple[int, int, int]] = (42, 137, 2026)
PINNED_ONNXRUNTIME_VERSION: Final[str] = "1.32.0"
ONNX_OPSET_VERSION: Final[int] = 18
ARTIFACT_BUNDLE_MAX_BYTES: Final[int] = 300 * 1024 * 1024  # 300 MiB hard cap
ARTIFACT_BUNDLE_MAX_FILES: Final[int] = 25


def seed_everything(seed: int = SEED) -> None:
    """Set deterministic seeds for Python, NumPy, and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch  # noqa: PLC0415 — lazy optional import (Colab only)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Verified Public Real Astrophysics Datasets (Zero Synthetic Data)
# ---------------------------------------------------------------------------
HF_HATS_LEGACYSURVEY: Final[str] = (
    "hf://datasets/hugging-science/mmu_legacysurvey_dr10_south_21@main"
)
HF_HATS_LEGACYSURVEY_FALLBACK: Final[str] = (
    "hf://datasets/hugging-science/MMU_LegacySurvey_North_DR11@main"
)
HF_HATS_DESI_DR1: Final[str] = "hf://datasets/hugging-science/mmu_desi_DR1@main"
HF_HATS_DESI_PROVABGS: Final[str] = "hf://datasets/UniverseTBD/mmu_desi_provabgs@main"
HF_HATS_SDSS_DR17_FALLBACK: Final[str] = "hf://datasets/UniverseTBD/mmu_sdss_dr17@main"
HF_HATS_GZ10: Final[str] = "hf://datasets/UniverseTBD/mmu_gz10@main"
HF_GZ10_FALLBACK: Final[str] = "mwalmsley/galaxy10_decals"
HF_TESS_BULK: Final[str] = "nyu-planet-finders/tess-ffi-200s-train"
HF_KEPLER_FALLBACK: Final[str] = "giggseh/kepler-lc-star-params"
NASA_TAP_URL: Final[str] = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# ---------------------------------------------------------------------------
# Contiguous Order-4 HEALPix Sky Splits (nside=16, NESTED, 13.4287 deg^2/tile)
# North Galactic Cap Equatorial DESI DR1 / Legacy Survey DR10 South Overlap
# ---------------------------------------------------------------------------
HEALPIX_ORDER: Final[int] = 4
HEALPIX_NSIDE: Final[int] = 16
HEALPIX_NESTED: Final[bool] = True
GZ10_OUTSIDE_HEALPIX_ORDER: Final[int] = 3
GZ10_OUTSIDE_HEALPIX_NSIDE: Final[int] = 8

TRAIN_HEALPIX_TILES: Final[tuple[int, ...]] = (
    1684, 1687, 1685, 1730, 1599, 1728, 1642,
    1729, 1640, 1643, 1641, 1646, 1635, 1644,
)  # 14 contiguous tiles (~188.0 deg^2), RA [171.91, 193.71], Dec [-4.48, +6.88]

GUARD_BAND_TRAIN_VAL_TILES: Final[tuple[int, ...]] = (
    1638, 1645, 1636, 1639,
)  # 4 excluded buffer tiles between Train and Val

VAL_HEALPIX_TILES: Final[tuple[int, ...]] = (
    1637, 1615, 1648,
)  # 3 contiguous tiles (~40.3 deg^2), RA [197.23, 204.96], Dec [-4.48, +4.48]

GUARD_BAND_VAL_TEST_TILES: Final[tuple[int, ...]] = (
    1626, 1649, 1624, 1627,
)  # 4 excluded buffer tiles between Val and Test

TEST_HEALPIX_TILES: Final[tuple[int, ...]] = (
    1625, 1619, 1628,
)  # 3 contiguous tiles (~40.3 deg^2), RA [208.48, 216.21], Dec [-4.48, +4.48]

SHOWCASE_TEST_TILE: Final[int] = 1625
ALL_ACTIVE_HEALPIX_TILES: Final[tuple[int, ...]] = (
    TRAIN_HEALPIX_TILES + VAL_HEALPIX_TILES + TEST_HEALPIX_TILES
)
ALL_GUARD_HEALPIX_TILES: Final[tuple[int, ...]] = (
    GUARD_BAND_TRAIN_VAL_TILES + GUARD_BAND_VAL_TEST_TILES
)
MIN_SPLIT_SEPARATION_DEG: Final[float] = 3.5  # Verified exact spherical polygon-vertex gap = 3.6889 deg (Train-Test = 14.2598 deg; > 2.0 deg GNN max radius)

# ---------------------------------------------------------------------------
# Uniform Galaxy Selection & Pillar 6 MDN Redshift Posterior Grid
# Ensures 100% rest-frame coverage of D_n(4000) and H_alpha inside 3800-9200 A
# ---------------------------------------------------------------------------
MMU_CROSSMATCH_RADIUS_ARCSEC: Final[float] = 1.0
MMU_Z_MIN: Final[float] = 0.015
MMU_Z_MAX: Final[float] = 0.350
MMU_R_MAG_MAX: Final[float] = 18.8
MMU_FLUX_R_MIN_NMGY: Final[float] = 10.0 ** ((22.5 - MMU_R_MAG_MAX) / 2.5)  # 3.01995 nmgy
MMU_MIN_GOOD_SPEC_FRAC: Final[float] = 0.80
SHOWCASE_GALAXY_COUNT: Final[int] = 4000

Z_GRID_MIN: Final[float] = 0.0
Z_GRID_MAX: Final[float] = 0.45
Z_GRID_BINS: Final[int] = 240
Z_GRID_DZ: Final[float] = (Z_GRID_MAX - Z_GRID_MIN) / Z_GRID_BINS  # 0.001875
BIMODAL_MIN_SEP_Z: Final[float] = 0.03
BIMODAL_MIN_REL_HEIGHT: Final[float] = 0.20

# ---------------------------------------------------------------------------
# Multi-Band Image & Calibrated DECaLS Lupton Asinh Constants
# ---------------------------------------------------------------------------
RAW_CUTOUT_SIZE: Final[int] = 160
MODEL_IMAGE_SIZE: Final[int] = 128
PIXEL_SCALE_ARCSEC: Final[float] = 0.262
IMAGE_BANDS: Final[tuple[str, str, str]] = ("g", "r", "z")
LEGACY_AB_ZEROPOINT: Final[float] = 22.5

# Official legacypipe DECaLS RGB stretch baseline (R=z, G=r, B=g)
# Verified against mmu_gz10 overlap histograms in Phase 1 so 1-sigma sky noise < 0.03.
LUPTON_Q: Final[float] = 8.0
LUPTON_ALPHA: Final[float] = 1.5
LUPTON_RGB_WEIGHTS: Final[dict[str, float]] = {"z": 1.5, "r": 3.4, "g": 6.0}
LUPTON_EPS: Final[float] = 1e-7

# ---------------------------------------------------------------------------
# 1D Optical Spectrum Log-Wavelength Grid & Vacuum Rest-Frame Lines (Angstroms)
# ---------------------------------------------------------------------------
SPEC_LAMBDA_MIN: Final[float] = 3800.0
SPEC_LAMBDA_MAX: Final[float] = 9200.0
SPEC_NUM_BINS: Final[int] = 1024  # Log-spaced (constant dv = 259.45 km/s per bin)
SPEC_PREVIEW_BINS: Final[int] = 64
SPEC_FLUX_CLIP_MIN: Final[float] = -10.0
SPEC_FLUX_CLIP_MAX: Final[float] = 50.0

# 7 canonical DESI vacuum rest-frame atomic lines used across config, backend, and UI
REST_SPECTRAL_LINES_VAC_A: Final[dict[str, float]] = {
    "[OII]": 3728.48,
    "D4000": 4000.00,
    "Hbeta": 4862.68,
    "[OIII]": 5008.24,
    "Halpha": 6564.61,
    "[NII]": 6585.27,
    "[SII]": 6718.29,
}

# Extended vacuum line catalog for optional scientific diagnostics
EXTENDED_REST_LINES_VAC_A: Final[dict[str, float]] = {
    **REST_SPECTRAL_LINES_VAC_A,
    "CaII_K": 3934.78,
    "CaII_H": 3969.59,
    "Hdelta": 4102.89,
    "G_band": 4305.61,
    "Hgamma": 4341.68,
    "[OIII]_4959": 4960.30,
    "Mg_Ib": 5176.70,
    "Na_ID": 5895.60,
    "[NII]_6548": 6549.86,
    "[SII]_6731": 6732.67,
}

# ---------------------------------------------------------------------------
# Non-Leaking Spectroscopic Quenching Target & Planck 2018 Cosmology (Pillar 7)
# ---------------------------------------------------------------------------
DN4000_BLUE_BAND_A: Final[tuple[float, float]] = (3850.0, 3950.0)
DN4000_RED_BAND_A: Final[tuple[float, float]] = (4000.0, 4100.0)
HALPHA_LINE_BAND_A: Final[tuple[float, float]] = (6550.0, 6578.0)
HALPHA_CONT_BLUE_A: Final[tuple[float, float]] = (6480.0, 6530.0)
HALPHA_CONT_RED_A: Final[tuple[float, float]] = (6600.0, 6650.0)
QUENCHED_DN4000_MIN: Final[float] = 1.60
QUENCHED_EW_HALPHA_MAX_A: Final[float] = 3.0

COSMO_H0_KMS_MPC: Final[float] = 67.4
COSMO_OMEGA_M: Final[float] = 0.315
COSMO_OMEGA_LAMBDA: Final[float] = 0.685
SPEED_OF_LIGHT_KMS: Final[float] = 299792.458
EXTINCTION_R_BAND_COEFF: Final[float] = 2.165  # Legacy Survey DR10 A_r / E(B-V)

GNN_MAX_RP_MPC: Final[float] = 2.0
GNN_MAX_DV_KMS: Final[float] = 1000.0
GNN_MAX_ANG_PREFILTER_DEG: Final[float] = 2.0
GNN_MAX_K_NEIGHBORS: Final[int] = 12
GNN_INTERIOR_Z_MAX: Final[float] = 0.22
GNN_INTERIOR_BOUNDARY_MPC: Final[float] = 1.5

# ---------------------------------------------------------------------------
# Galaxy Morphology & Exoplanet Light-Curve Taxonomies (Canonical Indices)
# ---------------------------------------------------------------------------
GZ10_CLASS_NAMES: Final[tuple[str, ...]] = (
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-Between Round Smooth",
    "Cigar-Shaped Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-On Without Bulge",
    "Edge-On With Bulge",
)
GZ10_ANOMALY_CLASS_IDS: Final[tuple[int, int]] = (0, 1)

LC_GLOBAL_BINS: Final[int] = 2001
LC_LOCAL_BINS: Final[int] = 201
LC_NORM_MODE: Final[str] = "median_mad_clip_-20_10"
LC_BLS_MIN_PERIOD_D: Final[float] = 0.5
LC_BLS_MAX_PERIOD_D: Final[float] = 13.5
LC_BLS_DURATIONS_D: Final[tuple[float, ...]] = (0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.22)
LC_SPLIT_RATIOS: Final[tuple[float, float, float]] = (0.70, 0.15, 0.15)
LC_SHOWCASE_COUNT: Final[int] = 250

LC_CLASS_NAMES: Final[tuple[str, ...]] = (
    "Confirmed Exoplanet",           # 0
    "Eclipsing Binary",              # 1
    "Non-Transit / Astrophysical FP",  # 2
)
LC_LABEL_MAP: Final[dict[str, int]] = {
    "planet": 0,
    "confirmed_exoplanet": 0,
    "eclipsing_binary": 1,
    "eb": 1,
    "non_transit": 2,
    "false_positive": 2,
}

# ---------------------------------------------------------------------------
# Serving ONNX Model Filenames (6 Pre-Optimized Models; ~70 MB Disk Total)
# ---------------------------------------------------------------------------
SERVING_ONNX_MODELS: Final[dict[str, str]] = {
    "vision_convnext_tiny": "vision_convnext_tiny_int8.onnx",
    "astroclip_img": "astroclip_img_int8.onnx",
    "transit_resnet1d": "transit_resnet1d_fp32.onnx",
    "vae_denoiser": "vae_denoiser_fp32.onnx",
    "redshift_mdn": "redshift_mdn_fp32.onnx",
    "transit_patchtst": "transit_patchtst_int8.onnx",
}


def build_preprocess_config_defaults() -> dict[str, Any]:
    """Return base runtime preprocessing metadata exported to preprocess_config.json."""
    return {
        "schema_version": "1.0.0",
        "onnxruntime_version": PINNED_ONNXRUNTIME_VERSION,
        "onnx_opset_version": ONNX_OPSET_VERSION,
        "image": {
            "size": MODEL_IMAGE_SIZE,
            "channel_order": ["R=z", "G=r", "B=g"],
            "lupton_Q": LUPTON_Q,
            "lupton_alpha": LUPTON_ALPHA,
            "lupton_rgb_weights": dict(LUPTON_RGB_WEIGHTS),
        },
        "spectrum": {
            "lambda_min_a": SPEC_LAMBDA_MIN,
            "lambda_max_a": SPEC_LAMBDA_MAX,
            "num_bins": SPEC_NUM_BINS,
            "preview_bins": SPEC_PREVIEW_BINS,
            "rest_lines_vac_a": dict(REST_SPECTRAL_LINES_VAC_A),
        },
        "redshift_grid": {
            "min": Z_GRID_MIN,
            "max": Z_GRID_MAX,
            "bins": Z_GRID_BINS,
            "dz": Z_GRID_DZ,
            "bimodal_min_sep_z": BIMODAL_MIN_SEP_Z,
            "bimodal_min_rel_height": BIMODAL_MIN_REL_HEIGHT,
        },
        "lightcurve": {
            "global_bins": LC_GLOBAL_BINS,
            "local_bins": LC_LOCAL_BINS,
            "norm_mode": LC_NORM_MODE,
            "bls_min_period_d": LC_BLS_MIN_PERIOD_D,
            "bls_max_period_d": LC_BLS_MAX_PERIOD_D,
        },
        "taxonomies": {
            "gz10_classes": list(GZ10_CLASS_NAMES),
            "lc_classes": list(LC_CLASS_NAMES),
        },
        "serving_models": dict(SERVING_ONNX_MODELS),
    }
