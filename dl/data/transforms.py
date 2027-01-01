"""Domain-authentic astronomical preprocessing for CosmoSight.

Covers:
1. Multi-band Legacy Survey DR10 cutout sanitization and calibrated DECaLS
   hue-preserving Lupton Asinh RGB scaling (Lupton et al. 2004, Eq. 3; R=z, G=r, B=g).
2. Realistic sky readout + photon-shot noise injection in [0, 1] RGB space.
3. Exact D4 dihedral symmetry group (8 rotations/reflections with zero interpolation loss).
4. Flux-conserving inverse-variance weighted 1D optical spectrum resampling onto a
   uniform 1,024-bin logarithmic wavelength grid (3800-9200 A, dv = 259.45 km/s).
5. Non-leaking DESI vacuum rest-frame spectroscopic quenching indices D_n(4000) and EW(Halpha).
6. Label-blind Box Least Squares (BLS) periodograms (both Astropy offline and a fast
   pure-NumPy vectorized coarse-to-fine BLS for live CPU serving) and dual-view
   (global: 2001 bins, local: 201 bins) exoplanet light-curve construction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dl import config


# ---------------------------------------------------------------------------
# 1. Multi-Band Cutout Sanitization & Calibrated Lupton Asinh RGB Stretch
# ---------------------------------------------------------------------------
def _extract_border_pixels(img_2d: np.ndarray, width: int = 8) -> np.ndarray:
    """Return border pixels (outer ``width`` rows/cols) of a 2D image."""
    h, w = img_2d.shape
    w_eff = min(width, max(1, min(h, w) // 4))
    mask = np.zeros((h, w), dtype=bool)
    mask[:w_eff, :] = True
    mask[-w_eff:, :] = True
    mask[:, :w_eff] = True
    mask[:, -w_eff:] = True
    return img_2d[mask]


def sanitize_and_crop_cutout(
    flux_grz: np.ndarray,
    ivar_grz: np.ndarray | None = None,
    mask_grz: np.ndarray | None = None,
    target_size: int = config.MODEL_IMAGE_SIZE,
    border_width: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize bad pixels, center-crop to ``target_size``, estimate sky noise,
    and conditionally subtract residual sky pedestal.

    Args:
        flux_grz: ``(3, H, W)`` float array in ``(g, r, z)`` nanomaggies.
        ivar_grz: Optional ``(3, H, W)`` inverse-variance array.
        mask_grz: Optional ``(3, H, W)`` integer/bool bad-pixel mask (non-zero = masked).
        target_size: Output spatial width/height (default 128).
        border_width: Border ring thickness in pixels for sky pedestal/noise estimation.

    Returns:
        Tuple of ``(clean_flux_grz: float32[3, S, S], sky_sigma_grz: float32[3])``.
    """
    flux = np.asarray(flux_grz, dtype=np.float32).copy()
    if flux.ndim != 3 or flux.shape[0] != 3:
        raise ValueError(f"Expected flux_grz shape (3, H, W), got {flux.shape}")

    _, h, w = flux.shape
    if h < target_size or w < target_size:
        raise ValueError(f"Cutout ({h}, {w}) is smaller than target_size={target_size}")

    invalid = ~np.isfinite(flux)
    if mask_grz is not None:
        invalid |= np.asarray(mask_grz) != 0
    if ivar_grz is not None:
        ivar = np.asarray(ivar_grz, dtype=np.float32)
        invalid |= (~np.isfinite(ivar)) | (ivar <= 0.0)
    else:
        ivar = None

    flux[invalid] = 0.0

    # Exact center crop (e.g., 160x160 -> [16:144, 16:144])
    y0 = (h - target_size) // 2
    x0 = (w - target_size) // 2
    flux_crop = flux[:, y0 : y0 + target_size, x0 : x0 + target_size]
    valid_crop = ~invalid[:, y0 : y0 + target_size, x0 : x0 + target_size]
    ivar_crop = ivar[:, y0 : y0 + target_size, x0 : x0 + target_size] if ivar is not None else None

    sky_sigma = np.zeros(3, dtype=np.float32)
    for b in range(3):
        border_vals = _extract_border_pixels(flux_crop[b], width=border_width)
        border_valid = _extract_border_pixels(valid_crop[b], width=border_width)
        good_vals = border_vals[border_valid]

        if good_vals.size >= 8:
            med = float(np.median(good_vals))
            mad_sigma = float(1.4826 * np.median(np.abs(good_vals - med)))
            if mad_sigma > 0.0 and abs(med) > 3.0 * mad_sigma:
                flux_crop[b] = flux_crop[b] - np.float32(med)
        else:
            mad_sigma = 0.0

        if ivar_crop is not None:
            b_ivar = _extract_border_pixels(ivar_crop[b], width=border_width)
            good_ivar = b_ivar[border_valid & (b_ivar > 0.0)]
            if good_ivar.size > 0:
                sky_sigma[b] = np.float32(np.median(1.0 / np.sqrt(good_ivar)))
            else:
                sky_sigma[b] = np.float32(mad_sigma)
        else:
            sky_sigma[b] = np.float32(mad_sigma)

    return flux_crop.astype(np.float32, copy=False), sky_sigma


def lupton_asinh_rgb(
    flux_grz: np.ndarray,
    weights: dict[str, float] | None = None,
    alpha: float = config.LUPTON_ALPHA,
    q: float = config.LUPTON_Q,
    eps: float = config.LUPTON_EPS,
) -> np.ndarray:
    """Convert sanitized ``(g, r, z)`` nanomaggy flux to hue-preserving Lupton RGB.

    Implements Lupton et al. (2004) Eq. 3 with channel mapping ``(R=z, G=r, B=g)``.
    With the calibrated DECaLS defaults (``z=1.5, r=3.4, g=6.0, alpha=1.5, Q=8.0``),
    typical 1-sigma DR10 sky noise (~0.005 nmgy) maps below 0.03 instead of creating
    blue background snow.

    Args:
        flux_grz: ``(3, H, W)`` float32 array in ``(g, r, z)`` order.
        weights: Optional per-band scale dict ``{"z": ..., "r": ..., "g": ...}``.
        alpha: Linear sensitivity multiplier.
        q: Asinh softening parameter.
        eps: Numerical floor for intensity division.

    Returns:
        ``float32[3, H, W]`` array in ``[0.0, 1.0]`` with channel order ``(R=z, G=r, B=g)``.
    """
    arr = np.asarray(flux_grz, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"Expected flux_grz shape (3, H, W), got {arr.shape}")

    w = weights if weights is not None else config.LUPTON_RGB_WEIGHTS
    b_ch = np.maximum(w["g"] * arr[0], 0.0)
    g_ch = np.maximum(w["r"] * arr[1], 0.0)
    r_ch = np.maximum(w["z"] * arr[2], 0.0)

    intensity = (r_ch + g_ch + b_ch) / 3.0
    factor = np.arcsinh(alpha * q * intensity) / (q * np.maximum(intensity, eps))

    r0 = r_ch * factor
    g0 = g_ch * factor
    b0 = b_ch * factor

    # Preserve hue for saturated cores by normalizing all channels by max(R0, G0, B0, 1.0)
    peak = np.maximum(np.maximum(r0, g0), np.maximum(b0, 1.0))
    rgb = np.stack([r0 / peak, g0 / peak, b0 / peak], axis=0)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False)


def center_crop_rgb(rgb: np.ndarray, target_size: int = config.MODEL_IMAGE_SIZE) -> np.ndarray:
    """Exact center-crop of ``(H, W, 3)`` or ``(3, H, W)`` RGB image with zero resize blur."""
    arr = np.asarray(rgb)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D RGB image, got shape {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[2] != 3:
        _, h, w = arr.shape
        y0, x0 = (h - target_size) // 2, (w - target_size) // 2
        return arr[:, y0 : y0 + target_size, x0 : x0 + target_size]
    h, w, _ = arr.shape
    y0, x0 = (h - target_size) // 2, (w - target_size) // 2
    return arr[y0 : y0 + target_size, x0 : x0 + target_size, :]


def fit_image_norm_stats(rgb_uint8_train: np.ndarray) -> tuple[list[float], list[float]]:
    """Compute Train-split per-channel RGB mean and std in ``[0.0, 1.0]`` space.

    Args:
        rgb_uint8_train: ``(N, H, W, 3)`` uint8 or ``(N, 3, H, W)`` float32 in ``[0, 1]``.

    Returns:
        ``(channel_mean[3], channel_std[3])`` computed strictly on Train images.
    """
    arr = np.asarray(rgb_uint8_train)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D image batch, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        scale = 1.0 / 255.0
    else:
        scale = 1.0

    # Accumulate in float64 to avoid precision loss over 50k cutouts
    axis = (0, 1, 2) if arr.shape[-1] == 3 else (0, 2, 3)
    mean = arr.mean(axis=axis, dtype=np.float64) * scale
    sq_mean = (arr.astype(np.float64) * scale) ** 2
    var = np.maximum(sq_mean.mean(axis=axis) - mean**2, 1e-6)
    std = np.sqrt(var)
    return [float(x) for x in mean], [float(x) for x in std]


def standardize_rgb(
    rgb_01: np.ndarray,
    channel_mean: list[float] | np.ndarray,
    channel_std: list[float] | np.ndarray,
) -> np.ndarray:
    """Standardize ``(3, H, W)`` or ``(B, 3, H, W)`` float32 RGB in ``[0, 1]``."""
    x = np.asarray(rgb_01, dtype=np.float32)
    mean = np.asarray(channel_mean, dtype=np.float32)
    std = np.maximum(np.asarray(channel_std, dtype=np.float32), 1e-6)
    if x.ndim == 3:
        return (x - mean[:, None, None]) / std[:, None, None]
    if x.ndim == 4:
        return (x - mean[None, :, None, None]) / std[None, :, None, None]
    raise ValueError(f"Expected 3D or 4D CHW tensor, got {x.shape}")


def inject_rgb_noise(
    clean_rgb_01: np.ndarray,
    rng: np.random.Generator | None = None,
    read_sigma_range: tuple[float, float] = (0.02, 0.09),
    shot_sigma_range: tuple[float, float] = (0.03, 0.12),
) -> tuple[np.ndarray, float]:
    """Add realistic telescope readout + photon-shot noise in ``[0, 1]`` Lupton RGB space.

    Returns:
        Tuple of ``(noisy_rgb_01: float32, effective_sigma: float)``.
    """
    gen = rng if rng is not None else np.random.default_rng()
    x = np.clip(np.asarray(clean_rgb_01, dtype=np.float32), 0.0, 1.0)
    sigma_read = float(gen.uniform(*read_sigma_range))
    sigma_shot = float(gen.uniform(*shot_sigma_range))
    std_map = np.sqrt(sigma_read**2 + (sigma_shot**2) * x)
    noisy = np.clip(x + gen.normal(0.0, 1.0, size=x.shape).astype(np.float32) * std_map, 0.0, 1.0)
    return noisy.astype(np.float32, copy=False), sigma_read


# ---------------------------------------------------------------------------
# 2. Exact D4 Dihedral Group Symmetry Transforms (Zero Interpolation Loss)
# ---------------------------------------------------------------------------
def apply_d4_transform(img: np.ndarray, k: int, channels_first: bool = True) -> np.ndarray:
    """Apply element ``k in {0..7}`` of the D4 dihedral group to an image.

    - ``k in 0..3``: counter-clockwise rotation by ``90 * k`` degrees.
    - ``k in 4..7``: rotation by ``90 * (k - 4)`` degrees followed by horizontal flip.
    """
    if not 0 <= k <= 7:
        raise ValueError(f"D4 index k must be in [0, 7], got {k}")
    axes = (-2, -1) if channels_first else (0, 1)
    flip_axis = -1 if channels_first else 1
    out = np.rot90(img, k=k % 4, axes=axes)
    if k >= 4:
        out = np.flip(out, axis=flip_axis)
    return np.ascontiguousarray(out)


def invert_d4_transform(img: np.ndarray, k: int, channels_first: bool = True) -> np.ndarray:
    """Exact group inverse of :func:`apply_d4_transform`."""
    if not 0 <= k <= 7:
        raise ValueError(f"D4 index k must be in [0, 7], got {k}")
    inv_k = ((4 - k) % 4) if k < 4 else k
    return apply_d4_transform(img, inv_k, channels_first=channels_first)


# ---------------------------------------------------------------------------
# 3. 1D Optical Spectrum Resampling (1,024 Log-Spaced Bins, 3800-9200 A)
# ---------------------------------------------------------------------------
def make_log_wavelength_grid(
    lambda_min: float = config.SPEC_LAMBDA_MIN,
    lambda_max: float = config.SPEC_LAMBDA_MAX,
    num_bins: int = config.SPEC_NUM_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical log-spaced bin centers and bin edges in vacuum Angstroms.

    Log spacing ensures constant velocity step ``dv = c * d(ln lambda) ≈ 259.45 km/s``
    so cosmological redshift ``(1 + z)`` acts as a pure translation along the bin axis.
    """
    log_centers = np.linspace(np.log(lambda_min), np.log(lambda_max), num_bins, dtype=np.float64)
    dlog = log_centers[1] - log_centers[0]
    log_edges = np.empty(num_bins + 1, dtype=np.float64)
    log_edges[0] = log_centers[0] - 0.5 * dlog
    log_edges[1:-1] = 0.5 * (log_centers[:-1] + log_centers[1:])
    log_edges[-1] = log_centers[-1] + 0.5 * dlog
    return np.exp(log_centers).astype(np.float32), np.exp(log_edges).astype(np.float64)


def resample_spectrum(
    wavelength_obs: np.ndarray,
    flux_raw: np.ndarray,
    ivar_raw: np.ndarray,
    mask_raw: np.ndarray | None = None,
    min_valid_fraction: float = config.MMU_MIN_GOOD_SPEC_FRAC,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Resample an observed DESI/SDSS 1D optical spectrum onto the 1,024 log grid.

    Uses flux-conserving inverse-variance weighted binning, then divides by robust
    per-spectrum continuum scale ``max(median, 1.4826 * MAD, 1e-3)`` clipped to
    ``[-10.0, 50.0]``.

    Returns:
        ``(flux_scaled: float32[1024], valid_mask: bool[1024], valid_fraction: float, accepted: bool)``
    """
    lam = np.asarray(wavelength_obs, dtype=np.float64)
    flx = np.asarray(flux_raw, dtype=np.float64)
    ivr = np.asarray(ivar_raw, dtype=np.float64)

    valid_raw = np.isfinite(lam) & np.isfinite(flx) & np.isfinite(ivr) & (ivr > 0.0)
    if mask_raw is not None:
        valid_raw &= np.asarray(mask_raw) == 0

    _, edges = make_log_wavelength_grid()
    num_bins = config.SPEC_NUM_BINS

    in_range = valid_raw & (lam >= edges[0]) & (lam < edges[-1])
    if not np.any(in_range):
        return (
            np.zeros(num_bins, dtype=np.float32),
            np.zeros(num_bins, dtype=bool),
            0.0,
            False,
        )

    bin_idx = np.searchsorted(edges, lam[in_range], side="right") - 1
    bin_idx = np.clip(bin_idx, 0, num_bins - 1)

    w = ivr[in_range]
    num = np.bincount(bin_idx, weights=flx[in_range] * w, minlength=num_bins)
    den = np.bincount(bin_idx, weights=w, minlength=num_bins)

    valid_mask = den > 0.0
    valid_fraction = float(valid_mask.mean())
    if valid_fraction < min_valid_fraction:
        return np.zeros(num_bins, dtype=np.float32), valid_mask, valid_fraction, False

    binned = np.zeros(num_bins, dtype=np.float64)
    binned[valid_mask] = num[valid_mask] / den[valid_mask]

    good_flux = binned[valid_mask]
    med = float(np.median(good_flux))
    mad_sigma = float(1.4826 * np.median(np.abs(good_flux - med)))
    scale = max(med, mad_sigma, 1e-3)

    flux_scaled = np.zeros(num_bins, dtype=np.float32)
    flux_scaled[valid_mask] = np.clip(
        binned[valid_mask] / scale,
        config.SPEC_FLUX_CLIP_MIN,
        config.SPEC_FLUX_CLIP_MAX,
    ).astype(np.float32)
    return flux_scaled, valid_mask, valid_fraction, True


def fit_spectrum_norm_stats(
    flux_scaled_train: np.ndarray, valid_mask_train: np.ndarray
) -> tuple[float, float]:
    """Fit global spectrum normalization ``(mu_f, sigma_f)`` strictly on Train valid bins."""
    flx = np.asarray(flux_scaled_train, dtype=np.float64)
    msk = np.asarray(valid_mask_train, dtype=bool)
    vals = flx[msk]
    if vals.size == 0:
        raise ValueError("No valid training spectral bins provided")
    mu = float(vals.mean())
    sigma = float(max(vals.std(), 1e-6))
    return mu, sigma


def apply_spectrum_norm(
    flux_scaled: np.ndarray, valid_mask: np.ndarray, mu_f: float, sigma_f: float
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize scaled spectrum using Train-fitted ``(mu_f, sigma_f)`` and zero masked bins."""
    msk = np.asarray(valid_mask, dtype=np.float32)
    norm = ((np.asarray(flux_scaled, dtype=np.float32) - np.float32(mu_f)) / np.float32(sigma_f)) * msk
    return norm.astype(np.float32, copy=False), msk


def downsample_spectrum_preview(
    flux: np.ndarray, valid_mask: np.ndarray, preview_bins: int = config.SPEC_PREVIEW_BINS
) -> np.ndarray:
    """Block-average a 1,024-bin spectrum into a 64-bin sparkline preview."""
    n = flux.shape[-1]
    if n % preview_bins != 0:
        raise ValueError(f"Spectrum length {n} not divisible by preview_bins={preview_bins}")
    step = n // preview_bins
    f_blk = np.asarray(flux, dtype=np.float32).reshape(preview_bins, step)
    m_blk = np.asarray(valid_mask, dtype=np.float32).reshape(preview_bins, step)
    den = m_blk.sum(axis=1)
    out = np.zeros(preview_bins, dtype=np.float32)
    good = den > 0.0
    out[good] = (f_blk[good] * m_blk[good]).sum(axis=1) / den[good]
    return out


# ---------------------------------------------------------------------------
# 4. Non-Leaking DESI Vacuum Rest-Frame Spectroscopic Quenching Indices
# ---------------------------------------------------------------------------
def compute_spectroscopic_quenching_indices(
    wavelength_obs: np.ndarray,
    flux_obs: np.ndarray,
    ivar_obs: np.ndarray,
    z_spec: float,
    mask_obs: np.ndarray | None = None,
    min_band_valid_frac: float = 0.50,
) -> dict[str, Any]:
    """Compute intrinsic spectroscopic quenching indices ``D_n(4000)`` and ``EW(Halpha)``.

    Evaluated strictly on galaxy ``i``'s own DESI vacuum rest-frame spectrum
    (``lambda_rest = lambda_obs / (1 + z_spec)``), with zero dependence on spatial
    coordinates or neighbor counts.

    Returns dict with keys: ``dn4000``, ``ew_halpha_a``, ``is_quenched_spec``, ``quench_valid``.
    """
    lam_rest = np.asarray(wavelength_obs, dtype=np.float64) / (1.0 + float(z_spec))
    flx = np.asarray(flux_obs, dtype=np.float64)
    ivr = np.asarray(ivar_obs, dtype=np.float64)
    valid = np.isfinite(lam_rest) & np.isfinite(flx) & np.isfinite(ivr) & (ivr > 0.0)
    if mask_obs is not None:
        valid &= np.asarray(mask_obs) == 0

    def _band_mask(lo: float, hi: float) -> tuple[np.ndarray, float]:
        in_band = (lam_rest >= lo) & (lam_rest <= hi)
        n_total = int(in_band.sum())
        if n_total == 0:
            return np.zeros_like(in_band), 0.0
        good = in_band & valid
        return good, float(good.sum()) / float(n_total)

    blue_m, blue_f = _band_mask(*config.DN4000_BLUE_BAND_A)
    red_m, red_f = _band_mask(*config.DN4000_RED_BAND_A)
    ha_m, ha_f = _band_mask(*config.HALPHA_LINE_BAND_A)
    cb_m, cb_f = _band_mask(*config.HALPHA_CONT_BLUE_A)
    cr_m, cr_f = _band_mask(*config.HALPHA_CONT_RED_A)

    quench_valid = (
        blue_f >= min_band_valid_frac
        and red_f >= min_band_valid_frac
        and ha_f >= min_band_valid_frac
        and cb_f >= min_band_valid_frac
        and cr_f >= min_band_valid_frac
    )
    if not quench_valid:
        return {
            "dn4000": float("nan"),
            "ew_halpha_a": float("nan"),
            "is_quenched_spec": False,
            "quench_valid": False,
        }

    # D_n(4000) in F_nu units: F_nu proportional to lambda^2 * F_lambda (Balogh et al. 1999)
    fnu_blue = float(np.mean((lam_rest[blue_m] ** 2) * flx[blue_m]))
    fnu_red = float(np.mean((lam_rest[red_m] ** 2) * flx[red_m]))
    if fnu_blue <= 1e-6:
        return {
            "dn4000": float("nan"),
            "ew_halpha_a": float("nan"),
            "is_quenched_spec": False,
            "quench_valid": False,
        }
    dn4000 = fnu_red / fnu_blue

    # H_alpha emission equivalent width (positive = emission)
    cont_vals = np.concatenate([flx[cb_m], flx[cr_m]])
    c_ha = float(np.median(cont_vals))
    denom = max(c_ha, 1e-3)
    order = np.argsort(lam_rest[ha_m])
    x_ha = lam_rest[ha_m][order]
    y_ha = (flx[ha_m][order] - c_ha) / denom
    ew_halpha = float(np.trapezoid(y_ha, x_ha)) if hasattr(np, "trapezoid") else float(np.trapz(y_ha, x_ha))

    is_quenched = bool(
        dn4000 >= config.QUENCHED_DN4000_MIN and ew_halpha < config.QUENCHED_EW_HALPHA_MAX_A
    )
    return {
        "dn4000": float(dn4000),
        "ew_halpha_a": float(ew_halpha),
        "is_quenched_spec": is_quenched,
        "quench_valid": True,
    }


# ---------------------------------------------------------------------------
# 5. Label-Blind Box Least Squares (BLS) & Dual-View Exoplanet Light Curves
# ---------------------------------------------------------------------------
def _rolling_median_detrend(flux: np.ndarray, window: int) -> np.ndarray:
    """Fast pure-NumPy strided rolling-median trend removal (zero scipy/astropy)."""
    n = flux.size
    if n < 5:
        return flux - np.median(flux)
    w = max(5, min(window, n if n % 2 == 1 else n - 1))
    if w % 2 == 0:
        w += 1
    half = w // 2
    padded = np.pad(flux, half, mode="edge")
    # Subsample stride for long curves to stay < 2 ms on CPU
    if w <= 51:
        windows = np.lib.stride_tricks.sliding_window_view(padded, w)
        trend = np.median(windows, axis=1)
    else:
        # Compute trend on coarse anchor grid and linearly interpolate
        step = max(1, w // 16)
        anchors = np.arange(0, n, step)
        vals = np.empty(anchors.size, dtype=np.float64)
        for idx, pos in enumerate(anchors):
            vals[idx] = np.median(padded[pos : pos + w])
        trend = np.interp(np.arange(n), anchors, vals)
    return flux - trend


def numpy_blind_bls(
    time_days: np.ndarray,
    flux_norm: np.ndarray,
    min_period_d: float = config.LC_BLS_MIN_PERIOD_D,
    max_period_d: float = config.LC_BLS_MAX_PERIOD_D,
    n_coarse_periods: int = 250,
    n_phase_bins: int = 64,
    duration_bins: tuple[int, ...] = (1, 2, 3, 4, 6),
) -> dict[str, float]:
    """Fast pure-NumPy vectorized coarse-to-fine BLS periodogram (< 10 ms on CPU).

    Designed for zero-Astropy live CSV uploads in ``backend/preprocessing.py``
    and verified for period parity against ``astropy.timeseries.BoxLeastSquares``
    in ``tests/test_sky_splits.py``.

    Returns dict: ``period_days``, ``t0_days``, ``duration_days``, ``depth``, ``snr``.
    """
    t = np.asarray(time_days, dtype=np.float64)
    y = np.asarray(flux_norm, dtype=np.float64)
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]

    if t.size < 20:
        return {"period_days": 1.0, "t0_days": float(t[0]) if t.size else 0.0, "duration_days": 0.125, "depth": 0.0, "snr": 0.0}

    t0_ref = float(t[0])
    dt = t - t0_ref
    span = float(dt[-1] - dt[0])
    p_hi = min(max_period_d, 0.5 * span)
    if p_hi <= min_period_d:
        p_hi = max(min_period_d * 1.1, 0.5 * span)

    # Zero-center and scale by robust MAD so dips are negative
    med = float(np.median(y))
    mad = float(1.4826 * np.median(np.abs(y - med)))
    y_centered = (y - med) / max(mad, 1e-6)

    def _eval_periods(periods: np.ndarray, n_bins: int, widths: tuple[int, ...]) -> tuple[float, float, float, float, float]:
        best_snr = -1.0
        best_p = float(periods[0])
        best_phi = 0.0
        best_dur = 0.125
        best_depth = 0.0

        # Wrap-around prefix sums let us evaluate all transit widths in O(n_bins)
        for p in periods:
            phase = (dt % p) / p  # [0, 1)
            bidx = np.minimum((phase * n_bins).astype(np.int64), n_bins - 1)
            counts = np.bincount(bidx, minlength=n_bins).astype(np.float64)
            sums = np.bincount(bidx, weights=y_centered, minlength=n_bins)

            # Circular double array for wrap-around boxcar dips
            c2 = np.concatenate([counts, counts])
            s2 = np.concatenate([sums, sums])
            pc = np.concatenate([[0.0], np.cumsum(c2)])
            ps = np.concatenate([[0.0], np.cumsum(s2)])
            total_c = float(counts.sum())
            total_s = float(sums.sum())

            for w in widths:
                if w >= n_bins // 2:
                    continue
                win_c = pc[w : w + n_bins] - pc[:n_bins]
                win_s = ps[w : w + n_bins] - ps[:n_bins]
                oot_c = total_c - win_c
                valid = (win_c >= 2.0) & (oot_c >= 4.0)
                if not np.any(valid):
                    continue
                in_mean = np.zeros(n_bins, dtype=np.float64)
                oot_mean = np.zeros(n_bins, dtype=np.float64)
                in_mean[valid] = win_s[valid] / win_c[valid]
                oot_mean[valid] = (total_s - win_s[valid]) / oot_c[valid]
                depth = oot_mean - in_mean  # positive for downward transit dip
                # Matched-filter transit SNR proxy
                snr = np.where(valid & (depth > 0.0), depth * np.sqrt((win_c * oot_c) / total_c), -1.0)
                idx = int(np.argmax(snr))
                if snr[idx] > best_snr:
                    best_snr = float(snr[idx])
                    best_p = float(p)
                    best_phi = (idx + 0.5 * w) / n_bins
                    best_dur = float(p * (w / n_bins))
                    best_depth = float(depth[idx] * max(mad, 1e-6))

        return best_p, best_phi, best_dur, best_depth, best_snr

    # Coarse log-frequency grid (uniform in frequency 1/P catches sharp narrow transits)
    freq_grid = np.linspace(1.0 / p_hi, 1.0 / min_period_d, n_coarse_periods)
    coarse_periods = 1.0 / freq_grid
    p_c, _, _, _, _ = _eval_periods(coarse_periods, n_phase_bins, duration_bins)

    # Fine refinement around coarse period (+/- 3% at 96 phase bins)
    fine_lo = max(min_period_d, p_c * 0.97)
    fine_hi = min(p_hi, p_c * 1.03)
    fine_periods = np.linspace(fine_lo, fine_hi, 65)
    p_best, phi_best, dur_best, depth_best, snr_best = _eval_periods(
        fine_periods, n_bins=96, widths=(1, 2, 3, 4, 6, 8)
    )

    t0_best = t0_ref + (phi_best % 1.0) * p_best
    return {
        "period_days": float(p_best),
        "t0_days": float(t0_best),
        "duration_days": float(np.clip(dur_best, 0.02, 0.35 * p_best)),
        "depth": float(max(depth_best, 0.0)),
        "snr": float(max(snr_best, 0.0)),
    }


def astropy_blind_bls(
    time_days: np.ndarray,
    flux_norm: np.ndarray,
    min_period_d: float = config.LC_BLS_MIN_PERIOD_D,
    max_period_d: float = config.LC_BLS_MAX_PERIOD_D,
    durations_d: tuple[float, ...] = config.LC_BLS_DURATIONS_D,
    bin_minutes: float = 10.0,
) -> dict[str, float]:
    """Label-blind Astropy BoxLeastSquares period search on 10-minute binned flux.

    Used identically across all 3 exoplanet classes during Phase 1 curation so
    models cannot shortcut exact TAP ephemerides vs. coarse fallback periods.
    """
    from astropy.timeseries import BoxLeastSquares  # noqa: PLC0415 — Phase 1 dev/Colab only

    t = np.asarray(time_days, dtype=np.float64)
    y = np.asarray(flux_norm, dtype=np.float64)
    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]

    if t.size < 30:
        return numpy_blind_bls(t, y, min_period_d=min_period_d, max_period_d=max_period_d)

    span = float(t[-1] - t[0])
    p_hi = min(max_period_d, 0.5 * span)
    if p_hi <= min_period_d * 1.05:
        return numpy_blind_bls(t, y, min_period_d=min_period_d, max_period_d=max_period_d)

    # 10-minute binning accelerates autopower ~3x with negligible transit dilution
    bin_d = bin_minutes / 1440.0
    n_bins = max(30, int(np.ceil(span / bin_d)))
    bidx = np.clip(((t - t[0]) / bin_d).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(bidx, minlength=n_bins)
    nonempty = counts > 0
    t_bin = np.bincount(bidx, weights=t, minlength=n_bins)[nonempty] / counts[nonempty]
    y_bin = np.bincount(bidx, weights=y, minlength=n_bins)[nonempty] / counts[nonempty]

    valid_durs = [d for d in durations_d if d < 0.8 * min_period_d]
    if not valid_durs:
        valid_durs = [0.04, 0.08]

    bls = BoxLeastSquares(t_bin, y_bin)
    res = bls.autopower(
        valid_durs,
        minimum_period=min_period_d,
        maximum_period=p_hi,
        objective="snr",
    )
    best = int(np.nanargmax(res.power))
    p_best = float(res.period[best])
    t0_best = float(res.transit_time[best])
    dur_best = float(res.duration[best])
    depth_best = float(max(res.depth[best], 0.0))
    snr_best = float(max(res.depth_snr[best], 0.0)) if hasattr(res, "depth_snr") else float(max(res.power[best], 0.0))

    # Fine local t0 refinement on full unbinned light curve
    phase = ((t - t0_best + 0.5 * p_best) % p_best) - 0.5 * p_best
    in_local = np.abs(phase) <= min(2.0 * dur_best, 0.5 * p_best)
    if np.sum(in_local) >= 10:
        shifts = np.linspace(-0.25 * dur_best, 0.25 * dur_best, 11)
        best_shift = 0.0
        best_dip = float("inf")
        for s in shifts:
            in_tr = np.abs(phase - s) <= 0.5 * dur_best
            if np.sum(in_tr) >= 3:
                m = float(np.median(y[in_tr]))
                if m < best_dip:
                    best_dip = m
                    best_shift = float(s)
        t0_best += best_shift

    return {
        "period_days": p_best,
        "t0_days": t0_best,
        "duration_days": dur_best,
        "depth": depth_best,
        "snr": snr_best,
    }


def _median_bin_phase(
    phase: np.ndarray, flux: np.ndarray, lo: float, hi: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median-bin values onto uniform ``[lo, hi]`` phase grid with explicit validity mask."""
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    out = np.zeros(n_bins, dtype=np.float32)
    valid = np.zeros(n_bins, dtype=np.float32)

    in_win = (phase >= lo) & (phase <= hi) & np.isfinite(flux)
    if not np.any(in_win):
        return centers, out, valid

    p_w = phase[in_win]
    f_w = flux[in_win]
    idx = np.clip(np.searchsorted(edges, p_w, side="right") - 1, 0, n_bins - 1)
    order = np.argsort(idx, kind="mergesort")
    idx_s = idx[order]
    f_s = f_w[order]
    unique_bins, starts, counts = np.unique(idx_s, return_index=True, return_counts=True)

    for b, st, cnt in zip(unique_bins, starts, counts, strict=True):
        out[b] = np.float32(np.median(f_s[st : st + cnt]))
        valid[b] = 1.0
    return centers, out, valid


def build_dual_view_lightcurve(
    flux_raw: np.ndarray,
    t_start: float,
    t_end: float,
    n_real: int | None = None,
    time_raw: np.ndarray | None = None,
    period_days: float | None = None,
    t0_days: float | None = None,
    duration_days: float | None = None,
    use_astropy_bls: bool = False,
) -> dict[str, Any]:
    """Strip repeat-padding, detrend, run label-blind BLS if needed, and build
    AstroNet/PatchTST dual views: ``global_view (2001)`` and ``local_view (201)``.

    Normalizes strictly via out-of-transit median subtraction and ``1.4826 * MAD_oot``
    scaling clipped to ``[-20.0, 10.0]`` (``LC_NORM_MODE = "median_mad_clip_-20_10"``).
    """
    flx = np.asarray(flux_raw, dtype=np.float64)
    if n_real is not None:
        length = min(int(n_real), flx.size, 11585)
        flx = flx[:length]
    else:
        length = flx.size

    if time_raw is not None:
        t = np.asarray(time_raw, dtype=np.float64)[:length]
    else:
        t = np.linspace(float(t_start), float(t_end), length, dtype=np.float64)

    finite = np.isfinite(t) & np.isfinite(flx)
    t = t[finite]
    flx = flx[finite]
    if t.size < 20:
        raise ValueError(f"Light curve has fewer than 20 finite samples ({t.size})")

    order = np.argsort(t)
    t = t[order]
    flx = flx[order]

    # Detrend slow stellar variability while keeping narrow planetary transits intact
    win = max(15, min(201, (t.size // 25) | 1))
    flx_detrended = _rolling_median_detrend(flx, window=win)

    if period_days is None or t0_days is None:
        bls_fn = astropy_blind_bls if use_astropy_bls else numpy_blind_bls
        bls = bls_fn(t, flx_detrended)
        p_use = bls["period_days"]
        t0_use = bls["t0_days"]
        d_use = duration_days if duration_days is not None else bls["duration_days"]
        bls_snr = bls["snr"]
    else:
        p_use = float(period_days)
        t0_use = float(t0_days)
        d_use = float(duration_days) if duration_days is not None else 0.125
        bls_snr = 0.0

    # Phase-fold centered on transit midpoint t0: phase in [-P/2, +P/2]
    phase = ((t - t0_use + 0.5 * p_use) % p_use) - 0.5 * p_use

    # Out-of-transit robust normalization (exclude |phase| <= D)
    oot = np.abs(phase) > max(d_use, 0.04)
    if np.sum(oot) < 10:
        oot = np.ones_like(phase, dtype=bool)
    med_oot = float(np.median(flx_detrended[oot]))
    mad_oot = float(1.4826 * np.median(np.abs(flx_detrended[oot] - med_oot)))
    scale = max(mad_oot, 1e-6)
    flx_norm = np.clip((flx_detrended - med_oot) / scale, -20.0, 10.0)

    g_phase, g_flux, g_mask = _median_bin_phase(
        phase, flx_norm, lo=-0.5 * p_use, hi=0.5 * p_use, n_bins=config.LC_GLOBAL_BINS
    )
    local_half = min(2.0 * max(d_use, 0.04), 0.5 * p_use)
    l_phase, l_flux, l_mask = _median_bin_phase(
        phase, flx_norm, lo=-local_half, hi=local_half, n_bins=config.LC_LOCAL_BINS
    )

    return {
        "global_phase": g_phase,
        "global_view": g_flux,
        "global_valid_mask": g_mask,
        "local_phase": l_phase,
        "local_view": l_flux,
        "local_valid_mask": l_mask,
        "period_days": float(p_use),
        "t0_days": float(t0_use),
        "duration_days": float(d_use),
        "bls_snr": float(bls_snr),
        "n_finite": int(t.size),
    }
