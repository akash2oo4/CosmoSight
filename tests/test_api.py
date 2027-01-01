"""Phase 4 FastAPI, Pure-Python FITS 4.0, DuckDB & ONNX Runtime CPU test suite (18 cases).

- Cases 1–15 (``@pytest.mark.unit``): run immediately on the local PyTorch-free laptop
  using miniature real Zstd Parquet/NPY artifacts + deterministic mock ONNX sessions to
  verify all 12 endpoints, FITS 4.0 edge cases, blind BLS, 413/422/503 guards, and
  unhandled-500 CORS headers.
- Cases 16–18 (``@pytest.mark.integration``): run strictly against the real exported
  ``data_artifacts/`` bundle with zero mocks (gated behind ``COSMOSIGHT_REQUIRE_REAL_ARTIFACTS=1``).
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import APIError, Settings
from backend.fits_reader import read_fits_image
from backend.main import create_app
from backend.preprocessing import DEFAULT_PREPROCESS_CONFIG


# ---------------------------------------------------------------------------
# Helpers: FITS 4.0 Binary Builders, PNG/CSV Builders & Miniature Artifact Fixture
# ---------------------------------------------------------------------------
def _fits_card(key: str, value: Any) -> bytes:
    if isinstance(value, bool):
        val_str = f"{'T' if value else 'F':>20s}"
    elif isinstance(value, int):
        val_str = f"{value:>20d}"
    elif isinstance(value, float):
        val_str = f"{value:>20.10G}"
    else:
        val_str = f"'{value}'"
    raw = f"{key:<8s}= {val_str}".ljust(80)[:80]
    return raw.encode("ascii")


def _fits_header_block(cards: list[tuple[str, Any]]) -> bytes:
    buf = b"".join(_fits_card(k, v) for k, v in cards) + b"END".ljust(80)
    rem = len(buf) % 2880
    if rem:
        buf += b" " * (2880 - rem)
    return buf


def _fits_pad_data(data: bytes) -> bytes:
    rem = len(data) % 2880
    return data if rem == 0 else data + (b"\x00" * (2880 - rem))


def _make_fits_image_bytes(
    arr: np.ndarray,
    bitpix: int = -32,
    bscale: float = 1.0,
    bzero: float = 0.0,
    blank: int | None = None,
    extra_cards: list[tuple[str, Any]] | None = None,
    wrap_mef_with_bintable: bool = False,
) -> bytes:
    dt_map = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}
    raw_bytes = np.ascontiguousarray(arr, dtype=np.dtype(dt_map[bitpix])).tobytes()
    dims = list(reversed(arr.shape))  # FITS Fortran order: NAXIS1=W, NAXIS2=H, [NAXIS3=C]

    hdu_cards: list[tuple[str, Any]] = []
    if wrap_mef_with_bintable:
        hdu_cards.append(("XTENSION", "IMAGE"))
    else:
        hdu_cards.append(("SIMPLE", True))
    hdu_cards.extend([("BITPIX", bitpix), ("NAXIS", len(dims))])
    for i, d in enumerate(dims, start=1):
        hdu_cards.append((f"NAXIS{i}", int(d)))
    if wrap_mef_with_bintable:
        hdu_cards.extend([("PCOUNT", 0), ("GCOUNT", 1)])
    if bscale != 1.0:
        hdu_cards.append(("BSCALE", bscale))
    if bzero != 0.0:
        hdu_cards.append(("BZERO", bzero))
    if blank is not None:
        hdu_cards.append(("BLANK", int(blank)))
    if extra_cards:
        hdu_cards.extend(extra_cards)

    img_hdu = _fits_header_block(hdu_cards) + _fits_pad_data(raw_bytes)
    if not wrap_mef_with_bintable:
        return img_hdu

    # Prepend empty Primary HDU (NAXIS=0) + BINTABLE extension with PCOUNT=128 heap bytes
    primary_hdu = _fits_header_block([("SIMPLE", True), ("BITPIX", 8), ("NAXIS", 0), ("EXTEND", True)])
    bt_data = _fits_pad_data(b"\x01" * (16 * 4 + 128))
    bt_hdu = _fits_header_block(
        [
            ("XTENSION", "BINTABLE"),
            ("BITPIX", 8),
            ("NAXIS", 2),
            ("NAXIS1", 16),
            ("NAXIS2", 4),
            ("PCOUNT", 128),
            ("GCOUNT", 1),
        ]
    ) + bt_data
    return primary_hdu + bt_hdu + img_hdu


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(10, 240, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_webp_bytes(seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="WEBP", quality=85)
    return buf.getvalue()


class _FakeOutputMeta:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeONNXSession:
    """Deterministic lightweight mock ONNX session for offline API unit tests only."""

    def __init__(self, model_key: str) -> None:
        self.model_key = model_key
        self._outputs_map = {
            "vision_convnext_tiny": ["logits", "ensemble_logits", "feature_map", "classifier_weights"],
            "astroclip_img": ["embedding", "vit_attn_rollout"],
            "vae_denoiser": ["denoised_image", "estimated_noise_sigma"],
            "redshift_mdn": [
                "z_grid", "pdf", "z_mean", "aleatoric_std", "epistemic_std",
                "components_pi", "components_mu", "components_sigma",
            ],
            "transit_patchtst": ["logits", "ensemble_logits", "temporal_attn", "local_attn"],
            "transit_resnet1d": ["logits", "ensemble_logits"],
        }

    def get_outputs(self) -> list[_FakeOutputMeta]:
        return [_FakeOutputMeta(n) for n in self._outputs_map[self.model_key]]

    def run(self, _out_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        if self.model_key == "vision_convnext_tiny":
            logits = np.array([[0.1, 0.2, 0.1, 0.1, 0.1, 2.5, 0.3, 0.2, 0.0, 0.0]], dtype=np.float32)
            ens = np.stack([logits, logits + 0.05, logits - 0.05], axis=1)
            fmap = np.ones((1, 768, 4, 4), dtype=np.float32) * 0.25
            fmap[:, :, 1:3, 1:3] = 1.0
            cw = np.ones((10, 768), dtype=np.float32) * 0.01
            return [logits, ens, fmap, cw]
        if self.model_key == "astroclip_img":
            emb = np.zeros((1, 256), dtype=np.float32)
            emb[0, 0] = 0.8
            emb[0, 1] = 0.6
            rollout = np.linspace(0.1, 1.0, 64, dtype=np.float32).reshape(1, 8, 8)
            return [emb, rollout]
        if self.model_key == "vae_denoiser":
            img = np.clip(feed["image"] * 0.15 + 0.12, 0.0, 1.0).astype(np.float32)
            return [img, np.array([[0.02]], dtype=np.float32)]
        if self.model_key == "redshift_mdn":
            dz = 0.45 / 240.0
            zg = np.linspace(0.5 * dz, 0.45 - 0.5 * dz, 240, dtype=np.float32)
            pdf = np.exp(-0.5 * ((zg - 0.15) / 0.02) ** 2).astype(np.float32)
            pdf = pdf / float(np.trapezoid(pdf, zg))
            return [
                zg,
                pdf[None, :],
                np.array([0.15], dtype=np.float32),
                np.array([0.018], dtype=np.float32),
                np.array([0.008], dtype=np.float32),
                np.full((1, 30), 1.0 / 30.0, dtype=np.float32),
                np.full((1, 30), 0.15, dtype=np.float32),
                np.full((1, 30), 0.02, dtype=np.float32),
            ]
        if self.model_key == "transit_patchtst":
            logits = np.array([[2.8, 0.3, -0.5]], dtype=np.float32)
            ens = np.stack([logits, logits + 0.1, logits - 0.1], axis=1)
            return [logits, ens, np.linspace(0.1, 1.0, 80, dtype=np.float32)[None, :], np.linspace(0.2, 1.0, 40, dtype=np.float32)[None, :]]
        if self.model_key == "transit_resnet1d":
            logits = np.array([[2.4, 0.4, -0.3]], dtype=np.float32)
            ens = np.stack([logits, logits + 0.05, logits - 0.05], axis=1)
            return [logits, ens]
        raise KeyError(self.model_key)


@pytest.fixture()
def mock_artifacts_dir(tmp_path: Path) -> Path:
    """Create a complete miniature 5-Parquet + 2-NPY + JSON artifact bundle for offline unit tests."""
    models_dir = tmp_path / "models_onnx"
    cat_dir = tmp_path / "catalog"
    bench_dir = tmp_path / "benchmarks"
    for d in (models_dir, cat_dir, bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. preprocess_config.json with compact 4-D PCA anomaly calibration
    cfg = json.loads(json.dumps(DEFAULT_PREPROCESS_CONFIG))
    cfg["anomaly_val_calibration"] = {
        "pca_dim": 4,
        "clip_mu_256": [0.0] * 256,
        "pca_components_kx256": [[1.0 if j == i else 0.0 for j in range(256)] for i in range(4)],
        "prec_kxk": [[1.0 if j == i else 0.0 for j in range(4)] for i in range(4)],
        "stats": {
            "mah_clip": {"median": 0.5, "mad": 0.2},
            "knn_clip": {"median": 0.1, "mad": 0.05},
            "vae_rec": {"median": 0.01, "mad": 0.005},
            "clip_disagree": {"median": 0.2, "mad": 0.1},
        },
        "live_weights": {"mah_clip": 0.5, "knn_clip": 0.5},
        "catalog_weights": {"vae_rec": 0.35, "mah_clip": 0.30, "clip_disagree": 0.35},
    }
    (models_dir / "preprocess_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # 2. 6 miniature galaxy rows across sky_showcase, cutouts_showcase, spectra_showcase, gnn_edges
    rng = np.random.default_rng(42)
    n_gal = 6
    dz = 0.45 / 240.0
    z_grid = np.linspace(0.5 * dz, 0.45 - 0.5 * dz, 240, dtype=np.float64)
    lam_1024 = np.geomspace(3800.0, 9200.0, 1024, dtype=np.float32)
    gz_classes = cfg["taxonomies"]["gz10_classes"]

    sky_rows, cut_rows, spec_rows = [], [], []
    anom_triples = [
        (3.2, 3.0, 0.5),  # Multi-Modal Anomaly
        (2.4, 0.4, 0.3),  # High Reconstruction Residual
        (0.2, 2.2, 0.1),  # Latent Space Outlier
        (0.1, 0.2, 2.3),  # Image-Spectrum Mismatch
        (0.3, 0.2, 0.1),
        (-0.2, 0.1, 0.0),
    ]
    z_vals = [0.12, 0.18, 0.22, 0.09, 0.15, 0.28]
    m_ids = [1, 5, 5, 0, 2, 7]

    for i in range(n_gal):
        oid = f"DESI_{1000 + i}"
        zt = z_vals[i]
        pdf = np.exp(-0.5 * ((z_grid - zt) / 0.018) ** 2)
        pdf = (pdf / np.trapezoid(pdf, z_grid)).astype(np.float32)
        probs = np.full(10, 0.02, dtype=np.float32)
        probs[m_ids[i]] = 0.82
        s_rec, s_mah, s_clip = anom_triples[i]
        a_score = 0.35 * s_rec + 0.30 * s_mah + 0.35 * s_clip

        sky_rows.append(
            {
                "row_idx": i,
                "obj_id": oid,
                "ra": 210.0 + i * 0.02,
                "dec": 1.0 + i * 0.01,
                "healpix_id": 1625,
                "z_true": zt,
                "z_pred": zt + 0.002,
                "z_std": 0.019,
                "z_aleatoric_std": 0.017,
                "z_epistemic_std": 0.008,
                "z_hdi90_low": max(0.0, zt - 0.03),
                "z_hdi90_high": min(0.45, zt + 0.03),
                "z_is_bimodal": False,
                "z_pdf_240": pdf.tolist(),
                "log_mstar": 10.4 + 0.1 * i,
                "mag_r": 16.5 + 0.2 * i,
                "morphology_id": m_ids[i],
                "morphology_label": gz_classes[m_ids[i]],
                "morphology_probs": probs.tolist(),
                "morphology_epistemic_std": 0.025,
                "umap_x": float(i) * 0.5,
                "umap_y": float(-i) * 0.3,
                "umap_z": float(i) * 0.1,
                "anomaly_score": float(a_score),
                "anomaly_vae_recon": float(s_rec),
                "anomaly_mahalanobis": float(s_mah),
                "anomaly_clip_disagree": float(s_clip),
                "denoise_psnr_db": 31.2,
                "denoise_flux_err_pct": 0.45,
                "gnn_env_prob": 0.72,
                "gnn_mlp_prob": 0.51,
                "is_quenched_spec": bool(i % 2 == 0),
                "dn4000": 1.75 if i % 2 == 0 else 1.25,
                "ew_halpha_a": 1.1 if i % 2 == 0 else 18.4,
            }
        )
        wb = _make_webp_bytes(seed=42 + i)
        cut_rows.append({"obj_id": oid, "raw_webp": wb, "denoised_webp": wb})
        flx = rng.normal(0.0, 1.0, size=1024).astype(np.float16)
        sattn = np.linspace(0.0, 1.0, 1024, dtype=np.float16)
        spec_rows.append(
            {
                "obj_id": oid,
                "wavelength_angstrom": lam_1024.tolist(),
                "flux_f16": flx.tobytes(),
                "ivar_mask": [1] * 1024,
                "spectral_attn_f16": sattn.tobytes(),
                "cam_grid": [int(x) for x in np.linspace(0, 255, 256)],
                "vit_attn_grid": [int(x) for x in np.linspace(0, 255, 64)],
                "spectrum_preview_flux": np.linspace(-1.0, 1.0, 64, dtype=np.float32).tolist(),
            }
        )

    pd.DataFrame(sky_rows).to_parquet(cat_dir / "sky_showcase.parquet", index=False, compression="zstd")
    pd.DataFrame(cut_rows).to_parquet(cat_dir / "cutouts_showcase.parquet", index=False, compression="zstd")
    pd.DataFrame(spec_rows).to_parquet(cat_dir / "spectra_showcase.parquet", index=False, compression="zstd")

    edge_rows = [
        {"src_obj_id": "DESI_1000", "dst_obj_id": "DESI_1001", "angular_sep_arcmin": 1.34, "comoving_dist_mpc": 0.48, "dv_kms": 115.0, "gatv2_attn_weight": 0.62},
        {"src_obj_id": "DESI_1000", "dst_obj_id": "DESI_1002", "angular_sep_arcmin": 2.68, "comoving_dist_mpc": 0.91, "dv_kms": 240.0, "gatv2_attn_weight": 0.38},
    ]
    pd.DataFrame(edge_rows).to_parquet(cat_dir / "gnn_edges.parquet", index=False, compression="zstd")

    # Embeddings aligned 1:1 with row_idx
    emb_img = rng.normal(size=(n_gal, 256)).astype(np.float32)
    emb_img[0] = 0.0
    emb_img[0, 0] = 0.8
    emb_img[0, 1] = 0.6
    emb_img /= np.linalg.norm(emb_img, axis=1, keepdims=True)
    emb_spec = emb_img.copy()
    np.save(cat_dir / "embeddings_img.npy", emb_img)
    np.save(cat_dir / "embeddings_spec.npy", emb_spec)

    # 3. Lightcurves showcase (3 classes)
    lc_classes = cfg["taxonomies"]["lc_classes"]
    lc_rows = []
    for j, (sid, lbl, p_vec) in enumerate(
        [
            ("TIC_1001", lc_classes[0], [0.92, 0.05, 0.03]),
            ("TIC_1002", lc_classes[1], [0.06, 0.88, 0.06]),
            ("TIC_1003", lc_classes[2], [0.04, 0.08, 0.88]),
        ]
    ):
        lc_rows.append(
            {
                "star_id": sid,
                "mission": "TESS",
                "true_label": lbl,
                "period_days": 2.5 + j,
                "epoch_t0_btjd": 1410.2 + j,
                "duration_hours": 3.1,
                "transit_depth_ppm": 1250.0,
                "bls_snr": 18.4,
                "radius_ratio": 0.035,
                "stellar_teff_k": 5600.0,
                "global_time": np.linspace(-1.25, 1.25, 2001, dtype=np.float32).tolist(),
                "global_flux": np.zeros(2001, dtype=np.float32).tolist(),
                "global_valid_mask": [1] * 2001,
                "global_attn": np.linspace(0.0, 1.0, 2001, dtype=np.float32).tolist(),
                "local_phase": np.linspace(-0.2, 0.2, 201, dtype=np.float32).tolist(),
                "local_flux": np.zeros(201, dtype=np.float32).tolist(),
                "local_attn": np.linspace(0.0, 1.0, 201, dtype=np.float32).tolist(),
                "pred_patchtst_probs": p_vec,
                "pred_patchtst_std": 0.02,
                "pred_resnet1d_probs": p_vec,
                "pred_resnet1d_std": 0.03,
                "pred_lgbm_probs": p_vec,
            }
        )
    pd.DataFrame(lc_rows).to_parquet(cat_dir / "lightcurves_showcase.parquet", index=False, compression="zstd")

    # 4. Canonical dl_metrics.json
    dl_metrics = {
        "schema_version": "1.0.0",
        "generated_at_utc": "2026-06-01T00:00:00Z",
        "datasets": {
            "healpix_order": 4,
            "healpix_nside": 16,
            "min_boundary_gap_deg": 3.6889,
            "sky_leakage_overlap_count": 0,
            "star_leakage_overlap_count": 0,
            "mmu_counts": {"train": 1000, "val": 200, "test": 200},
            "gz10_counts": {"train": 1000, "val": 200, "test": 200},
            "tess_counts": {"train": 800, "val": 150, "test": 150, "unique_stars": 1100},
        },
        "vision_leaderboard": [
            {"model": "ConvNeXt-Tiny", "paradigm": "cnn", "is_serving": True, "params_m": 28.6, "macro_f1": 0.84, "top1_acc": 0.86, "merger_pr_auc": 0.78, "ece": 0.03, "throughput_img_s": 420.0}
        ],
        "sequence_leaderboard": [
            {"model": "PatchTST Transformer", "paradigm": "transformer", "params_m": 1.42, "pr_auc": 0.91, "roc_auc": 0.97, "recall_at_1pct_fpr": 0.76, "macro_f1": 0.89, "cpu_latency_ms": 9.4}
        ],
        "ssl_label_efficiency": {
            "fractions_pct": [1, 10, 25, 100],
            "scratch_vit_macro_f1": [0.22, 0.45, 0.62, 0.77],
            "mae_linear_macro_f1": [0.41, 0.59, 0.68, 0.74],
            "mae_finetune_macro_f1": [0.49, 0.69, 0.78, 0.84],
            "mae_knn20_acc": 0.64,
        },
        "astroclip": {
            "i2s_recall_at_1": 0.14, "i2s_recall_at_5": 0.34, "i2s_recall_at_10": 0.48, "i2s_med_rank": 12.0,
            "s2i_recall_at_1": 0.13, "s2i_recall_at_5": 0.32, "s2i_recall_at_10": 0.46, "s2i_med_rank": 13.0,
            "redshift_knn_sigma_nmad": 0.022, "redshift_mlp_sigma_nmad": 0.017,
            "redshift_outlier_rate_pct": 1.8, "redshift_r2": 0.91,
            "redshift_scatter_sample": [{"z_true": 0.12, "z_pred": 0.122}],
        },
        "generative_anomaly": {
            "denoiser_psnr_db": 31.4, "denoiser_ssim": 0.94, "denoiser_flux_err_pct": 0.55,
            "anomaly_3sig_aef_1pct": 4.2, "anomaly_3sig_aef_5pct": 3.1, "anomaly_3sig_auroc": 0.82,
            "anomaly_2sig_live_aef_1pct": 3.6, "anomaly_2sig_live_aef_5pct": 2.7,
        },
        "uncertainty_mdn": {
            "nll": -1.85, "crps": 0.012, "coverage_90_pct": 90.4, "hdi90_sharpness": 0.058,
            "bimodal_fraction_pct": 8.2, "pit_ks_stat": 0.028, "pit_ks_pvalue": 0.42, "pit_w1": 0.015,
            "pit_bin_edges": np.linspace(0.0, 1.0, 21).tolist(),
            "pit_bin_densities": [1.0] * 20,
            "epistemic_audit": [{"model": "ConvNeXt-Tiny", "method": "ensemble_3head", "ece": 0.028, "nll": 0.41, "brier": 0.18}],
        },
        "gnn_leaderboard": [
            {"model": "Isolated Node-MLP", "regime": "full_test", "params_m": 0.14, "auroc": 0.81, "pr_auc": 0.72, "f1": 0.70},
            {"model": "Residual GATv2 Cosmic Web", "regime": "full_test", "params_m": 0.29, "auroc": 0.84, "pr_auc": 0.76, "f1": 0.74},
        ],
        "onnx_quantization": [
            {"model_key": "vision_convnext_tiny", "pytorch_fp32_ms": 62.0, "onnx_fp32_ms": 38.0, "onnx_int8_ms": 24.0, "fp32_size_mb": 109.0, "int8_size_mb": 30.5, "rss_mb": 260.0, "metric_name": "Macro-F1", "metric_delta_pct": -0.12, "max_fp32_abs_diff": 2e-5, "cam_max_abs_diff": 1e-6}
        ],
    }
    (bench_dir / "dl_metrics.json").write_text(json.dumps(dl_metrics), encoding="utf-8")
    return tmp_path


@pytest.fixture()
def unit_client(mock_artifacts_dir: Path) -> TestClient:
    """FastAPI TestClient backed by miniature Parquet/NPY catalog and deterministic mock ONNX sessions."""
    settings = Settings(artifacts_dir=mock_artifacts_dir, upload_semaphore_timeout_s=0.1)
    app = create_app(settings_override=settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        for key in app.state.onnx.available_models:
            app.state.onnx._sessions[key] = _FakeONNXSession(key)
            app.state.onnx.available_models[key] = True
        yield client


# ---------------------------------------------------------------------------
# Case 1: Fresh-Subprocess Zero-Heavy-Imports & Thread Discipline Guard
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_backend_imports_no_heavy_libs() -> None:
    """Fresh Python subprocess importing backend.main must load ZERO dl/torch/astropy/pandas/scipy/sklearn."""
    script = (
        "import os, sys, json\n"
        "os.environ['OPENBLAS_NUM_THREADS'] = '1'\n"
        "import backend.main\n"
        "forbidden = {'dl', 'torch', 'astropy', 'pandas', 'scipy', 'sklearn'}\n"
        "leaked = sorted(m for m in sys.modules if m.split('.')[0] in forbidden)\n"
        "print(json.dumps({\n"
        "  'leaked': leaked,\n"
        "  'omp': os.environ.get('OMP_NUM_THREADS'),\n"
        "  'openblas': os.environ.get('OPENBLAS_NUM_THREADS'),\n"
        "  'mkl': os.environ.get('MKL_NUM_THREADS'),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["leaked"] == [], f"Forbidden heavy modules imported by backend: {out['leaked']}"
    assert out["omp"] == "4"
    assert out["openblas"] == "1"  # setdefault must preserve caller/Docker override!
    assert out["mkl"] == "2"


# ---------------------------------------------------------------------------
# Case 2: GET /health
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_health_endpoint(mock_artifacts_dir: Path) -> None:
    settings = Settings(artifacts_dir=mock_artifacts_dir)
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "degraded"  # ONNX files not written in mock dir
        assert body["rss_mb"] > 0.0
        assert body["rss_limit_mb"] == 450
        assert body["loaded_sessions"] == []  # zero sessions loaded at cold startup
        assert set(body["available_models"].keys()) == {
            "vision_convnext_tiny",
            "astroclip_img",
            "transit_resnet1d",
            "vae_denoiser",
            "redshift_mdn",
            "transit_patchtst",
        }
        assert body["catalog_counts"]["galaxies"] == 6

        r_strict = client.get("/health?strict=true")
        assert r_strict.status_code == 503
        assert r_strict.json()["error"]["code"] == "ARTIFACTS_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Case 3: Pure-Python FITS 4.0 Reader Edge Cases (MEF, BINTABLE, 4-band, BLANK/BZERO, .fits.gz, Bomb)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_fits4_mef_4band_blank_bzero_gzip_and_pixel_bomb() -> None:
    # 1. MEF with empty Primary + BINTABLE (PCOUNT=128 heap) + HDU2 3D int16 with BLANK & BSCALE/BZERO
    cube_i16 = np.full((3, 32, 32), 100, dtype=np.int16)
    cube_i16[0, 0, 0] = -32768  # BLANK pixel
    cube_i16[1, 5, 5] = 2000
    mef_bytes = _make_fits_image_bytes(
        cube_i16,
        bitpix=16,
        bscale=0.5,
        bzero=32768.0,
        blank=-32768,
        wrap_mef_with_bintable=True,
    )
    res_mef = read_fits_image(mef_bytes)
    assert res_mef.input_format == "fits_3d"
    assert res_mef.flux_grz.shape == (3, 32, 32)
    assert np.isnan(res_mef.flux_grz[0, 0, 0])  # BLANK masked cleanly
    assert res_mef.flux_grz[1, 5, 5] == pytest.approx(2000.0 * 0.5 + 32768.0, rel=1e-5)

    # 2. 4-band DR10 cube -> slices [0, 1, 3]
    cube_4 = np.stack(
        [np.full((24, 24), float(c + 1), dtype=np.float32) for c in range(4)], axis=0
    )
    res_4 = read_fits_image(_make_fits_image_bytes(cube_4, bitpix=-32))
    assert res_4.input_format == "fits_4d_sliced"
    assert res_4.flux_grz.shape == (3, 24, 24)
    assert float(res_4.flux_grz[0, 0, 0]) == pytest.approx(1.0)
    assert float(res_4.flux_grz[1, 0, 0]) == pytest.approx(2.0)
    assert float(res_4.flux_grz[2, 0, 0]) == pytest.approx(4.0)
    assert res_4.warnings

    # 3. Valid .fits.gz payload
    gz_bytes = gzip.compress(mef_bytes)
    res_gz = read_fits_image(gz_bytes)
    assert res_gz.flux_grz.shape == (3, 32, 32)

    # 4. Gzip decompression bomb rejected with 413
    with pytest.raises(APIError) as exc_gz:
        read_fits_image(gzip.compress(b"A" * 2048), max_decompressed_bytes=1024)
    assert exc_gz.value.status_code == 413

    # 5. Pre-allocation pixel bomb (> 16,777,216 pixels) rejected with 413 BEFORE allocation
    bomb_hdr = _fits_header_block(
        [("SIMPLE", True), ("BITPIX", -32), ("NAXIS", 2), ("NAXIS1", 5000), ("NAXIS2", 5000)]
    )
    with pytest.raises(APIError) as exc_bomb:
        read_fits_image(bomb_hdr)
    assert exc_bomb.value.status_code == 413
    assert exc_bomb.value.code == "IMAGE_BOMB_REJECTED"

    # 6. Tile-compressed FITS (ZIMAGE=T) rejected with 422
    zimg_fits = (
        _fits_header_block([("SIMPLE", True), ("BITPIX", 8), ("NAXIS", 0), ("EXTEND", True)])
        + _fits_header_block(
            [
                ("XTENSION", "BINTABLE"),
                ("BITPIX", 8),
                ("NAXIS", 2),
                ("NAXIS1", 8),
                ("NAXIS2", 1),
                ("PCOUNT", 0),
                ("GCOUNT", 1),
                ("ZIMAGE", True),
            ]
        )
        + _fits_pad_data(b"\x00" * 8)
    )
    with pytest.raises(APIError) as exc_z:
        read_fits_image(zimg_fits)
    assert exc_z.value.status_code == 422
    assert exc_z.value.code == "COMPRESSED_FITS_UNSUPPORTED"

    # 7. Invalid 2-band FITS channels -> 422
    with pytest.raises(APIError) as exc_ch:
        read_fits_image(_make_fits_image_bytes(np.ones((2, 24, 24), dtype=np.float32), bitpix=-32))
    assert exc_ch.value.status_code == 422
    assert exc_ch.value.code == "INVALID_FITS_CHANNELS"


# ---------------------------------------------------------------------------
# Case 4: GET /api/sky/field & Filters
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_sky_field_and_filters(unit_client: TestClient) -> None:
    r = unit_client.get("/api/sky/field")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 6
    assert len(body["morphology_classes"]) == 10
    assert body["morphology_classes"][0]["id"] == 0

    rf = unit_client.get("/api/sky/field?morphology=5&z_min=0.15&z_max=0.25")
    assert rf.status_code == 200
    fbody = rf.json()
    assert fbody["total"] == 2
    assert all(o["morphology_id"] == 5 and 0.15 <= o["z_true"] <= 0.25 for o in fbody["objects"])

    rbad = unit_client.get("/api/sky/field?z_min=0.3&z_max=0.1")
    assert rbad.status_code == 422


# ---------------------------------------------------------------------------
# Case 5: GET /api/sky/object/{obj_id} Physics & GET /api/sky/cutout/{obj_id}/{variant}
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_sky_object_detail_physics_and_cutout_webp(unit_client: TestClient) -> None:
    r = unit_client.get("/api/sky/object/DESI_1000")
    assert r.status_code == 200
    d = r.json()
    assert d["obj_id"] == "DESI_1000"
    assert sum(p["prob"] for p in d["morphology"]["probabilities"]) == pytest.approx(1.0, abs=1e-2)
    rp = d["redshift_posterior"]
    assert len(rp["z_grid"]) == 240 and len(rp["pdf"]) == 240
    area = float(np.trapezoid(rp["pdf"], rp["z_grid"]))
    assert 0.96 <= area <= 1.04
    assert rp["hdi90_low"] <= rp["z_map"] <= rp["hdi90_high"]
    assert rp["aleatoric_std"] > 0.0 and rp["epistemic_std"] > 0.0

    # Verify exact DESI vacuum Halpha redshifted wavelength
    ha = next(m for m in d["spectrum"]["emission_lines"] if m["name"] == "Halpha")
    assert ha["observed_angstrom"] == pytest.approx(6564.61 * (1.0 + d["z_true"]), abs=0.1)
    assert len(d["cutouts"]["cam_grid"]) == 16 and len(d["cutouts"]["cam_grid"][0]) == 16
    assert len(d["cutouts"]["vit_attn_grid"]) == 8 and len(d["cutouts"]["vit_attn_grid"][0]) == 8
    assert len(d["cosmic_web"]["edges"]) == 2
    assert any(n["is_center"] and n["delta_ra_arcmin"] == 0.0 for n in d["cosmic_web"]["nodes"])

    for variant in ("raw", "denoised"):
        rc = unit_client.get(f"/api/sky/cutout/DESI_1000/{variant}")
        assert rc.status_code == 200
        assert rc.headers["content-type"] == "image/webp"
        assert "max-age=86400" in rc.headers["cache-control"]
        assert rc.content[:4] == b"RIFF" and rc.content[8:12] == b"WEBP"

    assert unit_client.get("/api/sky/cutout/DESI_1000/invalid").status_code == 422


# ---------------------------------------------------------------------------
# Case 6: Unknown Object 404 & Path Traversal / SQL Injection 422
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_sky_object_not_found_and_traversal(unit_client: TestClient) -> None:
    r404 = unit_client.get("/api/sky/object/DESI_999999")
    assert r404.status_code == 404 and r404.json()["error"]["code"] == "OBJECT_NOT_FOUND"
    # Encoded slash traversal is blocked by ASGI router/regex before reaching DuckDB
    assert unit_client.get("/api/sky/object/..%2Fetc%2Fpasswd").status_code in (404, 422)
    # Dot traversal & SQL injection characters in single path segment are rejected by SAFE_ID_PATTERN (422)
    assert unit_client.get("/api/sky/object/..etc_passwd").status_code == 422
    assert unit_client.get("/api/sky/object/DESI_1;DROP_TABLE").status_code == 422


# ---------------------------------------------------------------------------
# Case 7: POST /api/sky/infer-upload (Valid PNG, include_denoise=false, 2D/3D/4D/.fits.gz)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_sky_infer_upload_valid_png_and_fits_variants(unit_client: TestClient) -> None:
    png_bytes = _make_png_bytes(128, 128)
    r = unit_client.post(
        "/api/sky/infer-upload",
        files={"file": ("galaxy.png", png_bytes, "image/png")},
        data={"include_denoise": "true", "top_k_spectra": "5"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["input_format"] == "png"
    assert sum(p["prob"] for p in body["morphology"]["probabilities"]) == pytest.approx(1.0, abs=1e-2)
    assert body["cutouts"]["raw_webp_b64"].startswith("data:image/webp;base64,")
    assert body["cutouts"]["denoised_webp_b64"].startswith("data:image/webp;base64,")
    assert body["cutouts"]["flux_conservation_err_pct"] is not None
    assert len(body["nearest_spectra"]) == 5
    assert np.isfinite(body["anomaly_img_score"])

    # Decode returned WebP base64 cleanly
    raw_dec = base64.b64decode(body["cutouts"]["raw_webp_b64"].split(",", 1)[1])
    assert raw_dec[:4] == b"RIFF"

    # include_denoise=false skips denoiser cleanly
    r_nodn = unit_client.post(
        "/api/sky/infer-upload",
        files={"file": ("galaxy.png", png_bytes, "image/png")},
        data={"include_denoise": "false"},
    )
    assert r_nodn.status_code == 200
    nd = r_nodn.json()
    assert nd["cutouts"]["denoised_webp_b64"] is None
    assert nd["cutouts"]["flux_conservation_err_pct"] is None
    assert nd["timings_ms"]["denoiser"] == 0.0

    # Valid 2D FITS & 3D MEF FITS & .fits.gz
    rng = np.random.default_rng(7)
    f2d = _make_fits_image_bytes(rng.uniform(0.01, 5.0, size=(64, 64)).astype(np.float32), bitpix=-32)
    r2d = unit_client.post("/api/sky/infer-upload", files={"file": ("g2d.fits", f2d, "application/fits")})
    assert r2d.status_code == 200 and r2d.json()["input_format"] == "fits_2d" and r2d.json()["warnings"]

    f3d = _make_fits_image_bytes(
        rng.uniform(0.01, 5.0, size=(3, 64, 64)).astype(np.float32), bitpix=-32, wrap_mef_with_bintable=True
    )
    r3d = unit_client.post(
        "/api/sky/infer-upload", files={"file": ("g3d.fits.gz", gzip.compress(f3d), "application/gzip")}
    )
    assert r3d.status_code == 200 and r3d.json()["input_format"] == "fits_3d" and not r3d.json()["warnings"]


# ---------------------------------------------------------------------------
# Case 8: POST /api/sky/infer-upload Validation Errors (400 / 413 / 422)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_sky_infer_upload_validation_errors(unit_client: TestClient) -> None:
    assert unit_client.post("/api/sky/infer-upload", files={"file": ("empty.png", b"", "image/png")}).status_code == 400
    assert unit_client.post("/api/sky/infer-upload", files={"file": ("bad.txt", b"hello world", "text/plain")}).status_code == 422
    assert (
        unit_client.post(
            "/api/sky/infer-upload", files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\nCORRUPT", "image/png")}
        ).status_code
        == 400
    )
    assert (
        unit_client.post(
            "/api/sky/infer-upload", files={"file": ("tiny.png", _make_png_bytes(8, 8), "image/png")}
        ).status_code
        == 422
    )
    # 5,242,881 bytes -> 413 FILE_TOO_LARGE
    oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 5_242_880)
    r_big = unit_client.post("/api/sky/infer-upload", files={"file": ("big.png", oversized, "image/png")})
    assert r_big.status_code == 413
    assert r_big.json()["error"]["code"] == "FILE_TOO_LARGE"


# ---------------------------------------------------------------------------
# Case 9: GET /api/universe/umap & GET /api/retrieval/{mode}/{obj_id}
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_universe_umap_and_cross_modal_retrieval(unit_client: TestClient) -> None:
    ru = unit_client.get("/api/universe/umap")
    assert ru.status_code == 200
    ub = ru.json()
    assert ub["total"] == 6 and len(ub["points"]) == 6

    for mode in ("image-to-spectrum", "spectrum-to-image", "image-to-image"):
        rr = unit_client.get(f"/api/retrieval/{mode}/DESI_1000?k=4")
        assert rr.status_code == 200
        rb = rr.json()
        assert rb["latency_ms"] < 20.0
        assert len(rb["results"]) == 4
        sims = [m["cosine_similarity"] for m in rb["results"]]
        assert sims == sorted(sims, reverse=True)
        assert len(rb["results"][0]["spectrum_preview"]["flux"]) == 64
        if mode == "image-to-image":
            assert all(not m["is_exact_match"] for m in rb["results"])
        else:
            assert rb["results"][0]["is_exact_match"] is True

    assert unit_client.get("/api/retrieval/invalid-mode/DESI_1000").status_code == 422
    assert unit_client.get("/api/retrieval/image-to-spectrum/DESI_UNKNOWN").status_code == 404


# ---------------------------------------------------------------------------
# Case 10: GET /api/retrieval/anomalies Ordering & Route Precedence
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_retrieval_anomalies_ordering_and_reason_tags(unit_client: TestClient) -> None:
    r = unit_client.get("/api/retrieval/anomalies?limit=6")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 6
    scores = [it["anomaly_score"] for it in items]
    assert scores == sorted(scores, reverse=True)
    assert items[0]["reason_tag"] == "Multi-Modal Anomaly"
    assert {"High Reconstruction Residual", "Latent Space Outlier", "Image-Spectrum Mismatch"}.issubset(
        {it["reason_tag"] for it in items}
    )


# ---------------------------------------------------------------------------
# Case 11: GET /api/transits & GET /api/transits/{star_id}
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_transits_list_and_detail(unit_client: TestClient) -> None:
    rl = unit_client.get("/api/transits")
    assert rl.status_code == 200 and rl.json()["total"] == 3

    rp = unit_client.get("/api/transits?label=planet&mission=TESS&search=1001")
    assert rp.status_code == 200 and rp.json()["total"] == 1
    assert unit_client.get("/api/transits?label=bogus").status_code == 422

    rd = unit_client.get("/api/transits/TIC_1001")
    assert rd.status_code == 200
    d = rd.json()
    assert len(d["global_view"]["flux"]) == 2001
    assert len(d["local_view"]["flux"]) == 201
    assert len(d["verdicts"]) == 3
    assert {v["model"] for v in d["verdicts"]} == {
        "PatchTST Transformer",
        "Dual-View 1D-ResNet",
        "BLS + LightGBM Baseline",
    }
    assert unit_client.get("/api/transits/TIC_UNKNOWN").status_code == 404


# ---------------------------------------------------------------------------
# Case 12: POST /api/transits/infer-upload (Blind BLS, Short-Span Fallback, Validation)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_transits_infer_upload_valid_blind_bls_and_invalid(unit_client: TestClient) -> None:
    # Synthesize a 20-day light curve with clean P=2.5d periodic boxcar transits + '#' comments
    rng = np.random.default_rng(42)
    t = np.linspace(1400.0, 1420.0, 2000)
    true_p = 2.5
    true_t0 = 1401.1
    phase = ((t - true_t0 + 0.5 * true_p) % true_p) - 0.5 * true_p
    flux = 1.0 + rng.normal(0.0, 0.0004, size=t.size)
    flux[np.abs(phase) <= 0.06] -= 0.008

    lines = ["# NASA TESS synthetic verification curve", "btjd,pdcsap_flux"]
    lines.extend(f"{ti:.6f},{fi:.6f}" for ti, fi in zip(t, flux, strict=True))
    lines.append("1420.1,NaN")  # verify NaN row drop tracking
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    r = unit_client.post(
        "/api/transits/infer-upload", files={"file": ("tess_test.csv", csv_bytes, "text/csv")}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["phase_folded"] is True
    assert body["rows_dropped_nan"] == 1
    assert abs(body["used_period_days"] - true_p) / true_p < 0.03
    assert len(body["global_view"]["flux"]) == 2001
    assert len(body["local_view"]["flux"]) == 201
    assert len(body["verdicts"]) == 2

    # Short-span (< 1.5d) linear fallback with warning
    t_short = np.linspace(100.0, 100.8, 120)
    f_short = 1.0 + rng.normal(0.0, 0.001, size=120)
    csv_short = ("time,flux\n" + "\n".join(f"{a},{b}" for a, b in zip(t_short, f_short, strict=True))).encode("utf-8")
    rs = unit_client.post("/api/transits/infer-upload", files={"file": ("short.csv", csv_short, "text/csv")})
    assert rs.status_code == 200 and rs.json()["phase_folded"] is False and rs.json()["warnings"]

    # Validation errors
    assert unit_client.post("/api/transits/infer-upload", files={"file": ("empty.csv", b"", "text/csv")}).status_code == 400
    assert unit_client.post("/api/transits/infer-upload", files={"file": ("nof.csv", b"time,other\n1,2\n", "text/csv")}).status_code == 422
    assert unit_client.post("/api/transits/infer-upload", files={"file": ("few.csv", b"time,flux\n1,1\n2,2\n", "text/csv")}).status_code == 422
    big_csv = b"time,flux\n" + (b"1.0,1.0\n" * 700_000)
    assert unit_client.post("/api/transits/infer-upload", files={"file": ("big.csv", big_csv, "text/csv")}).status_code == 413


# ---------------------------------------------------------------------------
# Case 13: GET /api/research/benchmarks
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_research_benchmarks_endpoint(unit_client: TestClient) -> None:
    r = unit_client.get("/api/research/benchmarks")
    assert r.status_code == 200
    b = r.json()
    assert b["datasets"]["sky_leakage_overlap_count"] == 0
    assert b["datasets"]["star_leakage_overlap_count"] == 0
    assert len(b["uncertainty_mdn"]["pit_bin_edges"]) == 21
    assert len(b["gnn_leaderboard"]) >= 2


# ---------------------------------------------------------------------------
# Case 14: Missing Artifacts -> Degraded /health & 503 ARTIFACTS_UNAVAILABLE
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_missing_artifacts_returns_503_and_degraded_health(tmp_path: Path) -> None:
    app = create_app(settings_override=Settings(artifacts_dir=tmp_path))
    with TestClient(app) as client:
        rh = client.get("/health")
        assert rh.status_code == 200 and rh.json()["status"] == "degraded"
        for ep in ("/api/sky/field", "/api/research/benchmarks", "/api/transits"):
            r = client.get(ep)
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "ARTIFACTS_UNAVAILABLE"

        ru = client.post(
            "/api/sky/infer-upload", files={"file": ("g.png", _make_png_bytes(64, 64), "image/png")}
        )
        assert ru.status_code == 503 and ru.json()["error"]["code"] == "ARTIFACTS_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Case 15: Semaphore(2) 503 SERVER_BUSY Backpressure & Unhandled-500 CORS Preservation
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_upload_semaphore_backpressure_and_unhandled_500_cors(mock_artifacts_dir: Path) -> None:
    settings = Settings(
        artifacts_dir=mock_artifacts_dir,
        max_inflight_uploads=2,
        upload_semaphore_timeout_s=0.05,
        cors_origins="http://localhost:3000",
    )
    app = create_app(settings_override=settings)

    @app.get("/api/_test_boom")
    def _boom():
        raise RuntimeError("synthetic unhandled server error")

    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Verify unhandled 500 returns uniform JSON envelope AND preserves CORS header
        r500 = client.get("/api/_test_boom", headers={"Origin": "http://localhost:3000"})
        assert r500.status_code == 500
        assert r500.json()["error"]["code"] == "INTERNAL_ERROR"
        assert r500.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # 2. Drain both semaphore slots -> upload must immediately return 503 SERVER_BUSY + Retry-After
        app.state.upload_semaphore = asyncio.Semaphore(0)
        r_busy = client.post(
            "/api/sky/infer-upload", files={"file": ("g.png", _make_png_bytes(64, 64), "image/png")}
        )
        assert r_busy.status_code == 503
        assert r_busy.json()["error"]["code"] == "SERVER_BUSY"
        assert r_busy.headers.get("retry-after") == "1"


# ---------------------------------------------------------------------------
# Cases 16–18: Real Exported data_artifacts/ Integration, Latency (< 80 ms) & RSS (< 450 MB)
# ---------------------------------------------------------------------------
def _require_real_artifacts_client() -> TestClient:
    settings = Settings()
    manifest = settings.artifacts_dir / "manifest.sha256.json"
    require = os.environ.get("COSMOSIGHT_REQUIRE_REAL_ARTIFACTS", "0") == "1"
    if not manifest.is_file():
        if require:
            pytest.fail(f"COSMOSIGHT_REQUIRE_REAL_ARTIFACTS=1 but missing {manifest}")
        pytest.skip("Real data_artifacts/ bundle not hydrated yet (run Colab NB 04 first).")
    return TestClient(create_app(settings_override=settings))


@pytest.mark.integration
def test_real_artifacts_catalog_and_uploads() -> None:
    with _require_real_artifacts_client() as client:
        rh = client.get("/health?strict=true")
        assert rh.status_code == 200 and rh.json()["status"] == "ok"

        rf = client.get("/api/sky/field")
        assert rf.status_code == 200 and rf.json()["total"] >= 3000
        first_id = rf.json()["objects"][0]["obj_id"]

        assert client.get(f"/api/sky/object/{first_id}").status_code == 200
        rc = client.get(f"/api/sky/cutout/{first_id}/raw")
        assert rc.status_code == 200 and rc.headers["content-type"] == "image/webp"

        ru = client.post(
            "/api/sky/infer-upload", files={"file": ("real.webp", rc.content, "image/webp")}
        )
        assert ru.status_code == 200

        rt = client.get("/api/transits")
        assert rt.status_code == 200 and rt.json()["total"] >= 200
        assert client.get("/api/research/benchmarks").status_code == 200


@pytest.mark.integration
def test_real_artifacts_live_galaxy_latency_and_retrieval_under_20ms() -> None:
    with _require_real_artifacts_client() as client:
        first_id = client.get("/api/sky/field").json()["objects"][0]["obj_id"]
        cutout_bytes = client.get(f"/api/sky/cutout/{first_id}/raw").content

        # Warm up ONNX sessions once
        warm = client.post("/api/sky/infer-upload", files={"file": ("w.webp", cutout_bytes, "image/webp")})
        assert warm.status_code == 200

        totals, red_ms = [], []
        for _ in range(10):
            r = client.post("/api/sky/infer-upload", files={"file": ("t.webp", cutout_bytes, "image/webp")})
            assert r.status_code == 200
            tm = r.json()["timings_ms"]
            totals.append(tm["total_inference_ms"])
            red_ms.append(tm["redshift_posterior"])

        # Full 4-model (ConvNeXt-Tiny FP32 + AstroCLIP INT8 + MDN FP32 + Denoiser FP32)
        # + Forward-CAM + WebP encode CPU budget
        budget_ms = 160.0 if (os.cpu_count() or 2) >= 4 else 250.0
        assert float(np.median(totals)) < budget_ms
        assert float(np.median(red_ms)) < 5.0

        ret_lat = []
        for _ in range(50):
            rr = client.get(f"/api/retrieval/image-to-spectrum/{first_id}?k=8")
            assert rr.status_code == 200
            ret_lat.append(rr.json()["latency_ms"])
        assert float(np.median(ret_lat)) < 20.0


@pytest.mark.integration
def test_real_artifacts_rss_under_450mb_after_full_workload() -> None:
    """Measure peak serving RSS in a clean subprocess (excluding pytest/astropy/pandas)."""
    artifacts = Path(__file__).resolve().parent.parent / "data_artifacts"
    if not (artifacts / "manifest.sha256.json").exists():
        if os.environ.get("COSMOSIGHT_REQUIRE_REAL_ARTIFACTS", "0") == "1":
            pytest.fail(f"COSMOSIGHT_REQUIRE_REAL_ARTIFACTS=1 but missing {artifacts / 'manifest.sha256.json'}")
        pytest.skip("Real data_artifacts/ bundle not hydrated yet (run Colab NB 04 first).")

    code = """
import numpy as np
from fastapi.testclient import TestClient
from backend.main import create_app

with TestClient(create_app()) as client:
    first_id = client.get("/api/sky/field").json()["objects"][0]["obj_id"]
    cutout_bytes = client.get(f"/api/sky/cutout/{first_id}/raw").content
    assert client.post("/api/sky/infer-upload", files={"file": ("r.webp", cutout_bytes, "image/webp")}).status_code == 200
    assert client.get("/api/universe/umap").status_code == 200
    for _ in range(20):
        assert client.get(f"/api/retrieval/image-to-spectrum/{first_id}?k=8").status_code == 200
    assert client.get("/api/research/benchmarks").status_code == 200
    t = np.linspace(1400.0, 1410.0, 400)
    f = 1.0 + np.random.default_rng(1).normal(0.0, 0.001, size=400)
    csv_b = ("time,flux\\n" + "\\n".join(f"{a},{b}" for a, b in zip(t, f, strict=True))).encode("utf-8")
    assert client.post("/api/transits/infer-upload", files={"file": ("lc.csv", csv_b, "text/csv")}).status_code == 200
    rss = client.get("/health").json()["rss_mb"]
    print(f"RSS_MB={rss}")
    assert rss < 450.0, f"RSS {rss} MB >= 450 MB"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Clean-subprocess RSS check failed:\n{proc.stdout}\n{proc.stderr}"
