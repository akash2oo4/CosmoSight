"""Self-contained pure-NumPy & Pillow preprocessing for CosmoSight CPU serving.

Design invariants:
- ZERO imports from ``dl/``, ``torch``, ``astropy``, ``pandas``, ``scipy``, or ``sklearn``.
- Reads exact training constants strictly from ``preprocess_config.json`` exported in Phase 3
  (falling back to matching canonical defaults only if absent in isolated unit tests).
- Implements exact 1:1 train/serve parity for:
  * Calibrated DECaLS Lupton Asinh RGB scaling (Lupton et al. 2004 Eq. 3, R=z, G=r, B=g).
  * Pure-NumPy Forward-Only CAM and 1D attention interpolation.
  * Truncated MDN posterior summaries (MAP, mean, std, 90% HDI intervals, bimodal peaks).
  * 7 canonical DESI vacuum rest-frame spectral line markers.
  * Pure-NumPy vectorized coarse-to-fine blind BLS (< 10 ms) & dual-view light-curve binning.
"""

from __future__ import annotations

import base64
import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.config import APIError
from backend.fits_reader import FITS_MAGIC, GZIP_MAGIC, MAX_PIXELS, read_fits_image

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
MAX_CSV_ROWS = 200_000
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 4096

_TIME_COL_PRIORITY = ("time", "btjd", "bkjd", "bjd", "mjd", "t")
_FLUX_COL_PRIORITY = ("flux", "pdcsap_flux", "sap_flux", "flux_norm", "f")

# Canonical serving fallback defaults (identical to preprocess_config.json schema)
DEFAULT_PREPROCESS_CONFIG: dict[str, Any] = {
    "schema_version": "1.0.0",
    "onnxruntime_version": "1.32.0",
    "onnx_opset_version": 18,
    "image": {
        "size": 128,
        "channel_order": ["R=z", "G=r", "B=g"],
        "channel_mean": [0.12, 0.10, 0.08],
        "channel_std": [0.16, 0.14, 0.12],
        "lupton_Q": 8.0,
        "lupton_alpha": 1.5,
        "lupton_rgb_weights": {"z": 1.5, "r": 3.4, "g": 6.0},
        "convnext_temperature_baked": 1.0,
    },
    "spectrum": {
        "lambda_min_a": 3800.0,
        "lambda_max_a": 9200.0,
        "num_bins": 1024,
        "preview_bins": 64,
        "rest_lines_vac_a": {
            "[OII]": 3728.48,
            "D4000": 4000.00,
            "Hbeta": 4862.68,
            "[OIII]": 5008.24,
            "Halpha": 6564.61,
            "[NII]": 6585.27,
            "[SII]": 6718.29,
        },
    },
    "redshift_grid": {
        "min": 0.0,
        "max": 0.45,
        "bins": 240,
        "dz": 0.001875,
        "bimodal_min_sep_z": 0.03,
        "bimodal_min_rel_height": 0.20,
    },
    "lightcurve": {
        "global_bins": 2001,
        "local_bins": 201,
        "norm_mode": "median_mad_clip_-20_10",
        "bls_min_period_d": 0.5,
        "bls_max_period_d": 13.5,
    },
    "taxonomies": {
        "gz10_classes": [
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
        ],
        "lc_classes": [
            "Confirmed Exoplanet",
            "Eclipsing Binary",
            "Non-Transit / Astrophysical FP",
        ],
    },
    "serving_models": {
        "vision_convnext_tiny": "vision_convnext_tiny_int8.onnx",
        "astroclip_img": "astroclip_img_int8.onnx",
        "transit_resnet1d": "transit_resnet1d_fp32.onnx",
        "vae_denoiser": "vae_denoiser_fp32.onnx",
        "redshift_mdn": "redshift_mdn_fp32.onnx",
        "transit_patchtst": "transit_patchtst_int8.onnx",
    },
}


def load_preprocess_config(artifacts_dir: Path) -> dict[str, Any]:
    """Load ``preprocess_config.json`` merged safely over canonical defaults."""
    cfg_path = artifacts_dir / "models_onnx" / "preprocess_config.json"
    cfg = json.loads(json.dumps(DEFAULT_PREPROCESS_CONFIG))
    if cfg_path.exists():
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key, val in loaded.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg


# ---------------------------------------------------------------------------
# 1. Galaxy Cutout Decoding, Lupton Asinh Stretch & Standardization
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class PreprocessedGalaxy:
    input_format: str
    original_shape: list[int]
    warnings: list[str]
    display_rgb_01: np.ndarray  # float32[3, 128, 128] in [0, 1]
    model_tensor: np.ndarray    # float32[1, 3, 128, 128] standardized


def _border_sky_subtract(ch: np.ndarray, border_width: int = 8) -> np.ndarray:
    """Conditionally subtract border sky pedestal matching Phase 1 sanitize_and_crop_cutout."""
    h, w = ch.shape
    bw = min(border_width, max(1, min(h, w) // 4))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bw, :] = True
    mask[-bw:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True
    good = ch[mask]
    good = good[np.isfinite(good)]
    if good.size >= 8:
        med = float(np.median(good))
        mad = float(1.4826 * np.median(np.abs(good - med)))
        if mad > 0.0 and abs(med) > 3.0 * mad:
            return (ch - np.float32(med)).astype(np.float32)
    return ch


def lupton_asinh_rgb(flux_grz: np.ndarray, img_cfg: dict[str, Any]) -> np.ndarray:
    """Calibrated DECaLS Lupton Asinh RGB stretch (R=z, G=r, B=g) in ``[0, 1]``."""
    weights = img_cfg.get("lupton_rgb_weights", {"z": 1.5, "r": 3.4, "g": 6.0})
    alpha = float(img_cfg.get("lupton_alpha", 1.5))
    q = float(img_cfg.get("lupton_Q", 8.0))
    eps = 1e-7

    b_ch = np.maximum(float(weights["g"]) * flux_grz[0], 0.0)
    g_ch = np.maximum(float(weights["r"]) * flux_grz[1], 0.0)
    r_ch = np.maximum(float(weights["z"]) * flux_grz[2], 0.0)

    intensity = (r_ch + g_ch + b_ch) / 3.0
    factor = np.arcsinh(alpha * q * intensity) / (q * np.maximum(intensity, eps))

    r0 = r_ch * factor
    g0 = g_ch * factor
    b0 = b_ch * factor
    peak = np.maximum(np.maximum(r0, g0), np.maximum(b0, 1.0))
    return np.clip(np.stack([r0 / peak, g0 / peak, b0 / peak], axis=0), 0.0, 1.0).astype(np.float32)


def _center_crop_and_resize_chw(arr_3hw: np.ndarray, target_size: int) -> np.ndarray:
    """Square center-crop and bilinear resize each float32 channel to ``target_size``."""
    _, h, w = arr_3hw.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = arr_3hw[:, y0 : y0 + side, x0 : x0 + side]
    if side == target_size:
        return np.ascontiguousarray(cropped, dtype=np.float32)
    out = np.empty((3, target_size, target_size), dtype=np.float32)
    for c in range(3):
        pil = Image.fromarray(cropped[c], mode="F").resize(
            (target_size, target_size), resample=Image.Resampling.BILINEAR
        )
        out[c] = np.asarray(pil, dtype=np.float32)
    return out


def preprocess_galaxy_upload(
    payload: bytes,
    cfg: dict[str, Any],
    max_upload_bytes: int = 5_242_880,
) -> PreprocessedGalaxy:
    """Validate and preprocess PNG, JPEG, WebP, or uncompressed FITS/FITS.GZ galaxy upload."""
    if not payload:
        raise APIError(status_code=400, code="EMPTY_FILE", message="Uploaded file is empty.")

    img_cfg = cfg["image"]
    target_size = int(img_cfg.get("size", 128))
    mean = np.asarray(img_cfg["channel_mean"], dtype=np.float32)[:, None, None]
    std = np.maximum(np.asarray(img_cfg["channel_std"], dtype=np.float32)[:, None, None], 1e-6)

    is_fits = payload.startswith(FITS_MAGIC) or payload.startswith(GZIP_MAGIC)
    is_raster = (
        payload.startswith(PNG_MAGIC)
        or payload.startswith(JPEG_MAGIC)
        or (payload[:4] == b"RIFF" and payload[8:12] == b"WEBP")
    )

    if is_fits:
        fits_res = read_fits_image(payload, max_decompressed_bytes=max_upload_bytes)
        flux = fits_res.flux_grz.copy()
        _, h, w = flux.shape
        if min(h, w) < MIN_IMAGE_DIM or max(h, w) > MAX_IMAGE_DIM:
            raise APIError(
                status_code=422,
                code="INVALID_IMAGE_DIMENSIONS",
                message=f"FITS dimensions ({h}x{w}) must be between {MIN_IMAGE_DIM} and {MAX_IMAGE_DIM} px.",
                detail={"height": h, "width": w},
            )
        # Validate and fill non-finite pixels per channel
        for c in range(3):
            finite_mask = np.isfinite(flux[c])
            if not np.any(finite_mask):
                raise APIError(
                    status_code=400,
                    code="INVALID_FLUX_DATA",
                    message=f"FITS channel {c} contains no finite flux values.",
                )
            med_val = float(np.median(flux[c][finite_mask]))
            if not np.all(finite_mask):
                flux[c][~finite_mask] = med_val
            flux[c] = _border_sky_subtract(flux[c])
        if float(np.std(flux)) < 1e-12:
            raise APIError(
                status_code=400,
                code="INVALID_FLUX_DATA",
                message="FITS flux array has zero variance.",
            )
        flux_128 = _center_crop_and_resize_chw(flux, target_size)
        display_rgb_01 = lupton_asinh_rgb(flux_128, img_cfg)
        tensor = ((display_rgb_01 - mean) / std)[None, ...].astype(np.float32)
        return PreprocessedGalaxy(
            input_format=fits_res.input_format,
            original_shape=fits_res.original_shape,
            warnings=fits_res.warnings,
            display_rgb_01=display_rgb_01,
            model_tensor=np.ascontiguousarray(tensor),
        )

    if is_raster:
        try:
            with Image.open(io.BytesIO(payload)) as pil_img:
                pil_img.load()
                w, h = pil_img.size
                fmt = (pil_img.format or "image").lower()
                if min(h, w) < MIN_IMAGE_DIM or max(h, w) > MAX_IMAGE_DIM:
                    raise APIError(
                        status_code=422,
                        code="INVALID_IMAGE_DIMENSIONS",
                        message=f"Image dimensions ({w}x{h}) must be between {MIN_IMAGE_DIM} and {MAX_IMAGE_DIM} px.",
                        detail={"width": w, "height": h},
                    )
                rgb_img = pil_img.convert("RGB")
                side = min(w, h)
                x0 = (w - side) // 2
                y0 = (h - side) // 2
                cropped = rgb_img.crop((x0, y0, x0 + side, y0 + side))
                resized = (
                    cropped
                    if side == target_size
                    else cropped.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
                )
                hwc = np.asarray(resized, dtype=np.float32) / 255.0
                display_rgb_01 = np.ascontiguousarray(np.transpose(hwc, (2, 0, 1)), dtype=np.float32)
        except APIError:
            raise
        except Image.DecompressionBombError as exc:
            raise APIError(
                status_code=413,
                code="IMAGE_BOMB_REJECTED",
                message=f"Uploaded image exceeds the {MAX_PIXELS:,}-pixel safety limit.",
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise APIError(
                status_code=400,
                code="CORRUPT_IMAGE",
                message="Uploaded raster image is corrupted or unreadable.",
                detail={"reason": str(exc)},
            ) from exc

        tensor = ((display_rgb_01 - mean) / std)[None, ...].astype(np.float32)
        return PreprocessedGalaxy(
            input_format=fmt,
            original_shape=[int(h), int(w), 3],
            warnings=[],
            display_rgb_01=display_rgb_01,
            model_tensor=np.ascontiguousarray(tensor),
        )

    raise APIError(
        status_code=422,
        code="UNSUPPORTED_MEDIA_TYPE",
        message="Supported formats: PNG, JPEG, WebP, or uncompressed 2D/3D FITS (.fits / .fits.gz).",
    )


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Forward-Only XAI, WebP Encoding, Posterior & Line Helpers
# ---------------------------------------------------------------------------
def compute_forward_cam(
    feature_map: np.ndarray,
    classifier_weights: np.ndarray,
    class_idx: int,
    out_size: int = 16,
) -> list[list[float]]:
    """Exact pure-NumPy Forward-Only CAM upsampled to ``out_size x out_size`` in ``[0, 1]``."""
    fmap = np.asarray(feature_map, dtype=np.float32)
    if fmap.ndim == 4:
        fmap = fmap[0]
    w = np.asarray(classifier_weights, dtype=np.float32)[int(class_idx)]
    cam = np.maximum(np.tensordot(w, fmap, axes=([0], [0])), 0.0)
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    if cam.shape[0] != out_size or cam.shape[1] != out_size:
        pil = Image.fromarray(np.clip(cam * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
        up = pil.resize((out_size, out_size), resample=Image.Resampling.BILINEAR)
        cam = np.asarray(up, dtype=np.float32) / 255.0

    return [[round(float(v), 4) for v in row] for row in cam]


def upsample_1d_attention(attn_coarse: np.ndarray, target_len: int) -> list[float]:
    """Linearly interpolate coarse 1D token attention into ``[0, 1]``."""
    arr = np.asarray(attn_coarse, dtype=np.float32).ravel()
    if arr.size == 0:
        return [0.0] * target_len
    x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.interp(x_new, x_old, arr).astype(np.float32)
    mx = float(out.max())
    if mx > 1e-6:
        out = out / mx
    out = np.clip(out, 0.0, 1.0)
    return [round(float(v), 4) for v in out]


def encode_webp_data_uri(rgb_01_chw: np.ndarray, quality: int = 85) -> str:
    """Encode ``float32[3, H, W]`` in ``[0, 1]`` as a ``data:image/webp;base64,...`` URI."""
    hwc = np.clip(np.rint(np.transpose(np.clip(rgb_01_chw, 0.0, 1.0), (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(hwc, mode="RGB").save(buf, format="WEBP", quality=quality, method=4)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def compute_flux_conservation_err_pct(raw_01_chw: np.ndarray, denoised_01_chw: np.ndarray) -> float:
    """Relative total integrated flux conservation error (%) across RGB bands."""
    s_raw = float(np.sum(np.clip(raw_01_chw, 0.0, 1.0)))
    s_den = float(np.sum(np.clip(denoised_01_chw, 0.0, 1.0)))
    if s_raw <= 1e-6:
        return 0.0
    return round(abs(s_den - s_raw) / s_raw * 100.0, 3)


def assign_anomaly_reason_tag(s_rec: float, s_mah: float, s_clip: float) -> str:
    """Deterministic human-readable anomaly driver tag matching Phase 3 & Phase 4 contract."""
    high_count = sum(1 for v in (s_rec, s_mah, s_clip) if v > 2.5)
    if high_count >= 2:
        return "Multi-Modal Anomaly"
    idx = int(np.argmax([s_rec, s_mah, s_clip]))
    return ("High Reconstruction Residual", "Latent Space Outlier", "Image-Spectrum Mismatch")[idx]


def summarize_redshift_posterior(
    z_grid: np.ndarray,
    pdf_raw: np.ndarray,
    cfg: dict[str, Any],
    z_mean_override: float | None = None,
    aleatoric_std: float | None = None,
    epistemic_std: float | None = None,
) -> dict[str, Any]:
    """Compute trapezoid-normalized 240-bin posterior statistics, 90% HDI, and bimodality."""
    zg = np.asarray(z_grid, dtype=np.float64).ravel()
    pdf = np.maximum(np.asarray(pdf_raw, dtype=np.float64).ravel(), 0.0)
    area = float(np.trapezoid(pdf, zg))
    if area > 1e-12:
        pdf = pdf / area
    else:
        pdf = np.full_like(zg, 1.0 / max(float(zg[-1] - zg[0]), 1e-6))

    dz = float(zg[1] - zg[0]) if zg.size > 1 else 0.001875
    masses = pdf * dz
    masses = masses / max(float(masses.sum()), 1e-12)

    z_map = float(zg[int(np.argmax(pdf))])
    z_mean = float(z_mean_override) if z_mean_override is not None else float(np.sum(zg * masses))
    z_var = float(np.sum(((zg - z_mean) ** 2) * masses))
    z_std = float(np.sqrt(max(z_var, 0.0)))

    if aleatoric_std is None:
        aleatoric_std = z_std
    if epistemic_std is None:
        epistemic_std = 0.0

    # 90% Highest Density Interval (supports disconnected bimodal regions)
    order = np.argsort(pdf)[::-1]
    sel = np.zeros(zg.size, dtype=bool)
    cum = 0.0
    for idx in order:
        sel[idx] = True
        cum += float(masses[idx])
        if cum >= 0.90:
            break

    intervals: list[list[float]] = []
    i = 0
    while i < zg.size:
        if sel[i]:
            start = i
            while i + 1 < zg.size and sel[i + 1]:
                i += 1
            intervals.append([round(float(zg[start]), 5), round(float(zg[i]), 5)])
        i += 1
    if not intervals:
        intervals = [[round(float(zg[0]), 5), round(float(zg[-1]), 5)]]

    # Bimodality detection
    z_cfg = cfg.get("redshift_grid", {})
    min_sep = float(z_cfg.get("bimodal_min_sep_z", 0.03))
    min_rel = float(z_cfg.get("bimodal_min_rel_height", 0.20))
    peak_max = float(pdf.max())
    raw_peaks: list[tuple[float, float]] = []
    for k in range(1, zg.size - 1):
        if pdf[k] >= pdf[k - 1] and pdf[k] > pdf[k + 1] and pdf[k] >= min_rel * peak_max:
            raw_peaks.append((float(zg[k]), float(pdf[k])))
    raw_peaks.sort(key=lambda t: t[1], reverse=True)
    kept_modes: list[tuple[float, float]] = []
    for pz, pd_val in raw_peaks:
        if all(abs(pz - kz) >= min_sep for kz, _ in kept_modes):
            kept_modes.append((pz, pd_val))
    if not kept_modes:
        kept_modes = [(z_map, peak_max)]
    kept_modes.sort(key=lambda t: t[0])

    return {
        "z_grid": [round(float(x), 5) for x in zg],
        "pdf": [round(float(x), 5) for x in pdf],
        "z_map": round(z_map, 5),
        "z_mean": round(z_mean, 5),
        "z_std": round(z_std, 5),
        "aleatoric_std": round(float(aleatoric_std), 5),
        "epistemic_std": round(float(epistemic_std), 5),
        "hdi90_low": intervals[0][0],
        "hdi90_high": intervals[-1][1],
        "hdi90_intervals": intervals,
        "is_bimodal": len(kept_modes) >= 2,
        "modes": [{"z": round(mz, 5), "density": round(md, 5)} for mz, md in kept_modes],
    }


def compute_emission_lines(z_val: float, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute observed wavelengths for the 7 canonical DESI vacuum rest-frame lines."""
    spec_cfg = cfg["spectrum"]
    lam_min = float(spec_cfg.get("lambda_min_a", 3800.0))
    lam_max = float(spec_cfg.get("lambda_max_a", 9200.0))
    rest_lines = spec_cfg["rest_lines_vac_a"]
    markers: list[dict[str, Any]] = []
    for name, rest_a in rest_lines.items():
        obs_a = float(rest_a) * (1.0 + float(z_val))
        markers.append(
            {
                "name": str(name),
                "rest_angstrom": round(float(rest_a), 2),
                "observed_angstrom": round(obs_a, 2),
                "in_window": bool(lam_min <= obs_a <= lam_max),
            }
        )
    return markers


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Blind BLS (< 10 ms) & Light-Curve CSV Upload Preprocessing
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class PreprocessedLightCurve:
    rows_parsed: int
    rows_dropped_nan: int
    phase_folded: bool
    used_period_days: float | None
    used_t0_days: float | None
    warnings: list[str]
    global_time: np.ndarray        # float32[2001]
    global_view: np.ndarray        # float32[2001]
    global_valid_mask: np.ndarray  # float32[2001]
    local_phase: np.ndarray        # float32[201]
    local_view: np.ndarray         # float32[201]
    local_valid_mask: np.ndarray   # float32[201]


def _rolling_median_detrend(flux: np.ndarray, window: int) -> np.ndarray:
    """Fast pure-NumPy strided rolling-median baseline detrender."""
    n = flux.size
    if n < 5:
        return flux - float(np.median(flux))
    w = max(5, min(window | 1, n if n % 2 == 1 else n - 1))
    step = max(1, w // 4)
    anchors = np.arange(0, n, step, dtype=np.int64)
    if anchors[-1] != n - 1:
        anchors = np.append(anchors, n - 1)
    half = w // 2
    vals = np.empty(anchors.size, dtype=np.float64)
    for i, idx in enumerate(anchors):
        lo = max(0, int(idx) - half)
        hi = min(n, int(idx) + half + 1)
        vals[i] = float(np.median(flux[lo:hi]))
    trend = np.interp(np.arange(n, dtype=np.float64), anchors.astype(np.float64), vals)
    return flux - trend


def numpy_blind_bls(
    time_days: np.ndarray,
    flux_det: np.ndarray,
    min_period_d: float = 0.5,
    max_period_d: float = 13.5,
    n_coarse_periods: int = 250,
    n_phase_bins: int = 64,
    duration_bins: tuple[int, ...] = (1, 2, 3, 4, 6),
) -> dict[str, float]:
    """Fast pure-NumPy vectorized coarse-to-fine BLS periodogram (< 10 ms CPU)."""
    t = np.asarray(time_days, dtype=np.float64)
    y = np.asarray(flux_det, dtype=np.float64)
    t0_ref = float(t[0])
    dt = t - t0_ref
    span = float(dt[-1] - dt[0])
    p_hi = min(max_period_d, 0.5 * span)
    if p_hi <= min_period_d:
        p_hi = max(min_period_d * 1.1, 0.5 * span)

    med = float(np.median(y))
    mad = float(1.4826 * np.median(np.abs(y - med)))
    y_c = (y - med) / max(mad, 1e-6)

    def _eval(periods: np.ndarray, n_bins: int, widths: tuple[int, ...]) -> tuple[float, float, float, float]:
        best_snr = -1.0
        best_p = float(periods[0])
        best_phi = 0.0
        best_dur = 0.125
        for p in periods:
            phase = (dt % p) / p
            bidx = np.minimum((phase * n_bins).astype(np.int64), n_bins - 1)
            counts = np.bincount(bidx, minlength=n_bins).astype(np.float64)
            sums = np.bincount(bidx, weights=y_c, minlength=n_bins)
            c2 = np.concatenate([counts, counts])
            s2 = np.concatenate([sums, sums])
            pc = np.concatenate([[0.0], np.cumsum(c2)])
            ps = np.concatenate([[0.0], np.cumsum(s2)])
            tot_c = float(counts.sum())
            tot_s = float(sums.sum())
            for w in widths:
                if w >= n_bins // 2:
                    continue
                win_c = pc[w : w + n_bins] - pc[:n_bins]
                win_s = ps[w : w + n_bins] - ps[:n_bins]
                oot_c = tot_c - win_c
                valid = (win_c >= 2.0) & (oot_c >= 4.0)
                if not np.any(valid):
                    continue
                in_m = np.zeros(n_bins, dtype=np.float64)
                oot_m = np.zeros(n_bins, dtype=np.float64)
                in_m[valid] = win_s[valid] / win_c[valid]
                oot_m[valid] = (tot_s - win_s[valid]) / oot_c[valid]
                depth = oot_m - in_m
                snr = np.where(valid & (depth > 0.0), depth * np.sqrt((win_c * oot_c) / tot_c), -1.0)
                idx = int(np.argmax(snr))
                if snr[idx] > best_snr:
                    best_snr = float(snr[idx])
                    best_p = float(p)
                    best_phi = (idx + 0.5 * w) / n_bins
                    best_dur = float(p * (w / n_bins))
        return best_p, best_phi, best_dur, best_snr

    freq_grid = np.linspace(1.0 / p_hi, 1.0 / min_period_d, n_coarse_periods)
    p_c, _, _, _ = _eval(1.0 / freq_grid, n_phase_bins, duration_bins)
    fine_periods = np.linspace(max(min_period_d, p_c * 0.97), min(p_hi, p_c * 1.03), 65)
    p_best, phi_best, dur_best, snr_best = _eval(fine_periods, n_bins=96, widths=(1, 2, 3, 4, 6, 8))

    return {
        "period_days": float(p_best),
        "t0_days": float(t0_ref + (phi_best % 1.0) * p_best),
        "duration_days": float(np.clip(dur_best, 0.02, 0.35 * p_best)),
        "snr": float(max(snr_best, 0.0)),
    }


def _median_bin_1d(
    x: np.ndarray, y: np.ndarray, lo: float, hi: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median-bin values onto ``[lo, hi]`` with explicit validity mask."""
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    out = np.zeros(n_bins, dtype=np.float32)
    valid = np.zeros(n_bins, dtype=np.float32)

    in_win = (x >= lo) & (x <= hi) & np.isfinite(y)
    if not np.any(in_win):
        return centers, out, valid
    xw = x[in_win]
    yw = y[in_win]
    idx = np.clip(np.searchsorted(edges, xw, side="right") - 1, 0, n_bins - 1)
    order = np.argsort(idx, kind="mergesort")
    idx_s = idx[order]
    y_s = yw[order]
    uniq, starts, counts = np.unique(idx_s, return_index=True, return_counts=True)
    for b, st, cnt in zip(uniq, starts, counts, strict=True):
        out[b] = np.float32(np.median(y_s[st : st + cnt]))
        valid[b] = 1.0
    return centers, out, valid


def preprocess_lightcurve_csv(
    payload: bytes,
    cfg: dict[str, Any],
    period_days: float | None = None,
    t0_days: float | None = None,
    duration_hours: float | None = None,
) -> PreprocessedLightCurve:
    """Parse, detrend, blind-BLS phase-fold (or linear fallback), and dual-view bin CSV light curve."""
    if not payload:
        raise APIError(status_code=400, code="EMPTY_FILE", message="Uploaded CSV file is empty.")

    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise APIError(
            status_code=400,
            code="INVALID_CSV_ENCODING",
            message="Uploaded light-curve CSV must be valid UTF-8 text.",
        ) from exc

    # Strip blank lines and NASA/Lightkurve '#' comment headers before DictReader
    data_lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(data_lines) < 2:
        raise APIError(
            status_code=422,
            code="INSUFFICIENT_DATA_POINTS",
            message="CSV must contain a header row and at least 50 finite (time, flux) rows.",
        )
    if len(data_lines) - 1 > MAX_CSV_ROWS:
        raise APIError(
            status_code=413,
            code="FILE_TOO_LARGE",
            message=f"CSV contains {len(data_lines) - 1:,} rows, exceeding the {MAX_CSV_ROWS:,}-row ceiling.",
            detail={"max_rows": MAX_CSV_ROWS},
        )

    reader = csv.DictReader(data_lines)
    if not reader.fieldnames:
        raise APIError(status_code=422, code="MISSING_REQUIRED_COLUMNS", message="CSV header row is missing.")

    norm_map: dict[str, str] = {}
    for raw_name in reader.fieldnames:
        if raw_name is not None:
            norm_map[raw_name.strip().lower()] = raw_name

    time_key = next((norm_map[k] for k in _TIME_COL_PRIORITY if k in norm_map), None)
    flux_key = next((norm_map[k] for k in _FLUX_COL_PRIORITY if k in norm_map), None)
    if time_key is None or flux_key is None:
        raise APIError(
            status_code=422,
            code="MISSING_REQUIRED_COLUMNS",
            message="CSV must include a time column (time/btjd/bkjd/bjd/mjd/t) and a flux column (flux/pdcsap_flux/sap_flux).",
            detail={"found_columns": list(norm_map.keys())},
        )

    times: list[float] = []
    fluxes: list[float] = []
    dropped = 0
    total_rows = 0
    for row in reader:
        total_rows += 1
        t_raw = (row.get(time_key) or "").strip()
        f_raw = (row.get(flux_key) or "").strip()
        try:
            tv = float(t_raw)
            fv = float(f_raw)
        except ValueError:
            dropped += 1
            continue
        if not (np.isfinite(tv) and np.isfinite(fv)):
            dropped += 1
            continue
        times.append(tv)
        fluxes.append(fv)

    if len(times) < 50:
        raise APIError(
            status_code=422,
            code="INSUFFICIENT_DATA_POINTS",
            message=f"Need at least 50 finite light-curve rows; found {len(times)}.",
            detail={"valid_rows": len(times), "dropped_rows": dropped},
        )

    t = np.asarray(times, dtype=np.float64)
    f = np.asarray(fluxes, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    f = f[order]

    # Average duplicate timestamps cleanly
    uniq_t, inv = np.unique(t, return_inverse=True)
    if uniq_t.size != t.size:
        sums = np.bincount(inv, weights=f)
        cnts = np.bincount(inv)
        t = uniq_t
        f = sums / cnts

    span = float(t[-1] - t[0])
    if span <= 1e-6:
        raise APIError(status_code=422, code="ZERO_TIME_SPAN", message="Light-curve timestamps have zero span.")
    if float(np.std(f)) <= 1e-12:
        raise APIError(status_code=422, code="CONSTANT_FLUX", message="Light-curve flux is constant (zero variance).")

    lc_cfg = cfg["lightcurve"]
    n_global = int(lc_cfg.get("global_bins", 2001))
    n_local = int(lc_cfg.get("local_bins", 201))
    min_p = float(lc_cfg.get("bls_min_period_d", 0.5))
    max_p = float(lc_cfg.get("bls_max_period_d", 13.5))

    win = max(15, min(201, (t.size // 25) | 1))
    f_det = _rolling_median_detrend(f, window=win)

    warnings: list[str] = []
    phase_folded = False
    used_period: float | None = None
    used_t0: float | None = None
    dur_d = (float(duration_hours) / 24.0) if (duration_hours is not None and duration_hours > 0) else 0.125

    if period_days is not None and period_days > 0.0:
        used_period = float(period_days)
        if t0_days is not None:
            used_t0 = float(t0_days)
        else:
            # 5-point moving average minimum as dip center
            k = min(5, f_det.size)
            sm = np.convolve(f_det, np.ones(k) / k, mode="same")
            used_t0 = float(t[int(np.argmin(sm))])
        phase_folded = True
    elif span >= 1.5:
        bls = numpy_blind_bls(t, f_det, min_period_d=min_p, max_period_d=max_p)
        if bls["snr"] >= 3.0:
            used_period = bls["period_days"]
            used_t0 = bls["t0_days"]
            if duration_hours is None:
                dur_d = bls["duration_days"]
            phase_folded = True
        else:
            warnings.append(
                "Blind BLS peak fell below SNR 3.0; binned in linear time around deepest 3-hour boxcar dip."
            )
    else:
        warnings.append(
            f"Light-curve span ({span:.2f} d < 1.5 d) is too short for blind BLS; binned in linear time."
        )

    if phase_folded and used_period is not None and used_t0 is not None:
        phase = ((t - used_t0 + 0.5 * used_period) % used_period) - 0.5 * used_period
        oot = np.abs(phase) > max(dur_d, 0.04)
        if int(np.sum(oot)) < 10:
            oot = np.ones_like(phase, dtype=bool)
        med_oot = float(np.median(f_det[oot]))
        mad_oot = float(1.4826 * np.median(np.abs(f_det[oot] - med_oot)))
        f_norm = np.clip((f_det - med_oot) / max(mad_oot, 1e-6), -20.0, 10.0)

        g_axis, g_flux, g_mask = _median_bin_1d(phase, f_norm, -0.5 * used_period, 0.5 * used_period, n_global)
        local_half = min(2.0 * max(dur_d, 0.04), 0.5 * used_period)
        l_axis, l_flux, l_mask = _median_bin_1d(phase, f_norm, -local_half, local_half, n_local)
    else:
        # Linear time fallback centered on deepest ~3-hour boxcar dip
        med = float(np.median(f_det))
        mad = float(1.4826 * np.median(np.abs(f_det - med)))
        f_norm = np.clip((f_det - med) / max(mad, 1e-6), -20.0, 10.0)

        cadence_d = max(float(np.median(np.diff(t))), 1e-4)
        box_pts = max(3, min(f_norm.size // 4, int(round(0.125 / cadence_d))))
        kernel = np.ones(box_pts, dtype=np.float64) / float(box_pts)
        dip_center = float(t[int(np.argmin(np.convolve(f_norm, kernel, mode="same")))])
        used_t0 = dip_center

        g_axis, g_flux, g_mask = _median_bin_1d(t, f_norm, float(t[0]), float(t[-1]), n_global)
        local_half = max(0.05 * span, 0.25)
        l_axis, l_flux, l_mask = _median_bin_1d(
            t - dip_center, f_norm, -local_half, local_half, n_local
        )

    return PreprocessedLightCurve(
        rows_parsed=total_rows,
        rows_dropped_nan=dropped,
        phase_folded=phase_folded,
        used_period_days=round(used_period, 6) if used_period is not None else None,
        used_t0_days=round(used_t0, 6) if used_t0 is not None else None,
        warnings=warnings,
        global_time=g_axis,
        global_view=g_flux,
        global_valid_mask=g_mask,
        local_phase=l_axis,
        local_view=l_flux,
        local_valid_mask=l_mask,
    )


async def read_upload_bounded(upload_file: Any, max_bytes: int, chunk_size: int = 65536) -> bytes:
    """Stream-read an uploaded file in 64 KiB chunks, aborting immediately above ``max_bytes``."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise APIError(
                status_code=413,
                code="FILE_TOO_LARGE",
                message=f"Uploaded file exceeds the {max_bytes:,}-byte (5 MiB) limit.",
                detail={"max_bytes": max_bytes, "received_bytes": total},
            )
        chunks.append(chunk)
    return b"".join(chunks)
