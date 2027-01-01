"""Classical ML proof baselines (Run R0) on identical held-out splits.

Provides quantitative apples-to-apples proof that Deep Learning pillars decisively
outperform engineered classical feature sets on raw scientific imagery and light curves:
1. Vision Classic ML Baseline: 350-D astrophysical morphology (band moments, color ratios,
   CAS, Gini, M20, 36 radial surface-brightness rings, second-order shape moments, and
   288-D central HOG) -> LightGBM 10-class classifier.
2. Exoplanet Sequence Classic ML Baseline: 42-D photometric/transit summary features
   (global moments, local V-vs-U geometry, secondary eclipse, multi-width boxcar BLS proxy,
   and FFT spectral peaks) -> LightGBM 3-class classifier.

Headless CLI (colab-mcp or local):
    python -m dl.baselines.classic_ml_baselines --work-dir /content/cosmosight_work
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import kurtosis, skew

from dl import config
from dl.eval.astro_metrics import compute_classification_metrics, compute_transit_metrics


# ---------------------------------------------------------------------------
# 1. 350-D Handcrafted Galaxy Image Descriptor (Pure NumPy + SciPy)
# ---------------------------------------------------------------------------
def _to_chw_float01(images: np.ndarray) -> np.ndarray:
    """Convert ``(N, H, W, 3)`` uint8 or ``(N, 3, H, W)`` float to ``float32[N, 3, H, W]`` in ``[0, 1]``."""
    arr = np.asarray(images)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape[-1] == 3 and arr.shape[1] != 3:
        arr = np.transpose(arr, (0, 3, 1, 2))
    out = arr.astype(np.float32)
    if arr.dtype == np.uint8 or float(out.max()) > 1.5:
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def _compute_cas_gini_m20(r_img: np.ndarray) -> np.ndarray:
    """Compute 5 classic morphology indices ``[C, A, S, Gini, M20]`` on 2D r-band cutout."""
    h, w = r_img.shape
    cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(yy - cy, xx - cx)
    pos = np.maximum(r_img, 0.0)
    total = float(pos.sum()) + 1e-6

    # Concentration C = 5 * log10(r80 / r20)
    order = np.argsort(rr.ravel())
    r_sorted = rr.ravel()[order]
    cum_flux = np.cumsum(pos.ravel()[order]) / total
    r20 = float(r_sorted[min(int(np.searchsorted(cum_flux, 0.20)), r_sorted.size - 1)]) + 0.5
    r80 = float(r_sorted[min(int(np.searchsorted(cum_flux, 0.80)), r_sorted.size - 1)]) + 0.5
    conc = 5.0 * np.log10(max(r80 / max(r20, 1e-3), 1e-3))

    # Asymmetry A (180-degree rotation residual)
    rot180 = np.rot90(r_img, 2)
    asym = float(np.abs(r_img - rot180).sum() / (2.0 * np.abs(r_img).sum() + 1e-6))

    # Smoothness / Clumpiness S (high-frequency residual after sigma=3 smoothing)
    smooth = gaussian_filter(pos, sigma=3.0)
    clump = float(np.maximum(pos - smooth, 0.0).sum() / total)

    # Gini coefficient over central circular aperture (r <= 0.45 * min(h, w))
    ap_vals = np.sort(pos[rr <= 0.45 * min(h, w)])
    n = ap_vals.size
    if n > 1 and ap_vals.sum() > 1e-6:
        idx = np.arange(1, n + 1, dtype=np.float64)
        gini = float(((2.0 * idx - n - 1.0) * ap_vals).sum() / (n * ap_vals.sum()))
    else:
        gini = 0.0

    # M20 (second-order moment of brightest 20% pixels relative to total moment)
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    m_tot = float((pos * r2).sum()) + 1e-6
    f_flat = pos.ravel()
    r2_flat = r2.ravel()
    desc = np.argsort(f_flat)[::-1]
    cum_top = np.cumsum(f_flat[desc])
    k20 = max(1, int(np.searchsorted(cum_top, 0.20 * total)) + 1)
    m_20_num = float((f_flat[desc[:k20]] * r2_flat[desc[:k20]]).sum()) + 1e-6
    m20 = float(np.log10(m_20_num / m_tot))

    return np.array([conc, asym, clump, gini, m20], dtype=np.float32)


def _compute_central_hog_288(lum_2d: np.ndarray) -> np.ndarray:
    """Compute exact 288-D HOG on central 64x64 crop (4x4 16px cells, 3x3 2x2-cell blocks, 8 bins)."""
    h, w = lum_2d.shape
    y0, x0 = max(0, (h - 64) // 2), max(0, (w - 64) // 2)
    crop = lum_2d[y0 : y0 + 64, x0 : x0 + 64]
    if crop.shape != (64, 64):
        pad_y = max(0, 64 - crop.shape[0])
        pad_x = max(0, 64 - crop.shape[1])
        crop = np.pad(crop, ((0, pad_y), (0, pad_x)), mode="edge")[:64, :64]

    gy = np.zeros_like(crop, dtype=np.float32)
    gx = np.zeros_like(crop, dtype=np.float32)
    gy[1:-1, :] = crop[2:, :] - crop[:-2, :]
    gx[:, 1:-1] = crop[:, 2:] - crop[:, :-2]
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)  # unsigned [0, 180)

    n_bins = 8
    bin_w = 180.0 / n_bins
    cells = np.zeros((4, 4, n_bins), dtype=np.float32)
    for cy in range(4):
        for cx in range(4):
            m_cell = mag[cy * 16 : (cy + 1) * 16, cx * 16 : (cx + 1) * 16].ravel()
            a_cell = ang[cy * 16 : (cy + 1) * 16, cx * 16 : (cx + 1) * 16].ravel()
            bidx = np.minimum((a_cell / bin_w).astype(np.int64), n_bins - 1)
            cells[cy, cx] = np.bincount(bidx, weights=m_cell, minlength=n_bins).astype(np.float32)

    # 3x3 overlapping 2x2-cell blocks -> 9 * 4 * 8 = 288 dims with L2-Hys normalization
    blocks: list[np.ndarray] = []
    for by in range(3):
        for bx in range(3):
            vec = cells[by : by + 2, bx : bx + 2, :].ravel()
            norm = float(np.sqrt(np.sum(vec * vec) + 1e-6))
            vec = np.minimum(vec / norm, 0.2)
            norm2 = float(np.sqrt(np.sum(vec * vec) + 1e-6))
            blocks.append(vec / norm2)
    return np.concatenate(blocks, axis=0).astype(np.float32)


def extract_galaxy_handcrafted_features(images: np.ndarray) -> np.ndarray:
    """Extract deterministic ``float32[N, 350]`` classical astrophysics + HOG descriptors.

    Breakdown (18 + 5 + 36 + 3 + 288 = 350):
    - 18: Per-band (R=z, G=r, B=g) mean/std/skew/p90/p99 (15) + 3 log color ratios.
    -  5: CAS (Concentration, Asymmetry, Smoothness), Gini, M20 on r-band (G channel).
    - 36: 12 concentric radial surface-brightness rings x 3 bands.
    -  3: Second-order central moments (semi-major sigma, axis ratio b/a, cos(2*theta)).
    - 288: Central 64x64 multi-block HOG descriptor.
    """
    imgs = _to_chw_float01(images)
    n, _, h, w = imgs.shape
    yy, xx = np.mgrid[:h, :w]
    cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
    rr = np.hypot(yy - cy, xx - cx)
    ring_edges = np.linspace(0.0, 0.5 * min(h, w), 13)
    ring_masks = [(rr >= ring_edges[k]) & (rr < ring_edges[k + 1]) for k in range(12)]

    feats = np.zeros((n, 350), dtype=np.float32)
    for i in range(n):
        im = imgs[i]  # (3, H, W)
        # 1. 18 band moments + 3 log color ratios
        band_stats: list[float] = []
        band_means: list[float] = []
        for c in range(3):
            vals = im[c].ravel()
            m = float(vals.mean())
            s = float(vals.std())
            sk = float(skew(vals)) if s > 1e-6 else 0.0
            p90, p99 = np.percentile(vals, [90.0, 99.0])
            band_stats.extend([m, s, sk, float(p90), float(p99)])
            band_means.append(m)
        eps = 1e-4
        colors = [
            float(np.log((band_means[1] + eps) / (band_means[0] + eps))),
            float(np.log((band_means[2] + eps) / (band_means[1] + eps))),
            float(np.log((band_means[2] + eps) / (band_means[0] + eps))),
        ]
        f18 = np.array(band_stats + colors, dtype=np.float32)

        # 2. 5 CAS/Gini/M20 on r-band (channel 1)
        r_band = im[1]
        f5 = _compute_cas_gini_m20(r_band)

        # 3. 36 radial surface-brightness rings (12 rings x 3 bands)
        f36 = np.array(
            [float(im[c][rm].mean()) if np.any(rm) else 0.0 for c in range(3) for rm in ring_masks],
            dtype=np.float32,
        )

        # 4. 3 second-order shape moments
        w_pos = np.maximum(r_band, 0.0)
        w_sum = float(w_pos.sum()) + 1e-6
        my = float((w_pos * yy).sum() / w_sum)
        mx = float((w_pos * xx).sum() / w_sum)
        dy, dx = yy - my, xx - mx
        mu_xx = float((w_pos * dx * dx).sum() / w_sum)
        mu_yy = float((w_pos * dy * dy).sum() / w_sum)
        mu_xy = float((w_pos * dx * dy).sum() / w_sum)
        tr = mu_xx + mu_yy
        disc = float(np.sqrt(max((mu_xx - mu_yy) ** 2 + 4.0 * mu_xy * mu_xy, 0.0)))
        lam1 = max(0.5 * (tr + disc), 1e-6)
        lam2 = max(0.5 * (tr - disc), 1e-6)
        theta = 0.5 * np.arctan2(2.0 * mu_xy, mu_xx - mu_yy)
        f3 = np.array([np.sqrt(lam1), np.sqrt(lam2 / lam1), np.cos(2.0 * theta)], dtype=np.float32)

        # 5. 288 HOG on luminance
        lum = 0.299 * im[0] + 0.587 * im[1] + 0.114 * im[2]
        f288 = _compute_central_hog_288(lum)

        row = np.concatenate([f18, f5, f36, f3, f288], axis=0)
        feats[i] = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

    return feats


# ---------------------------------------------------------------------------
# 2. 42-D Handcrafted Exoplanet Light-Curve Descriptor (Pure NumPy + SciPy)
# ---------------------------------------------------------------------------
def extract_lightcurve_features(
    global_views: np.ndarray,
    global_masks: np.ndarray,
    local_views: np.ndarray,
    local_masks: np.ndarray,
) -> np.ndarray:
    """Extract deterministic ``float32[N, 42]`` transit geometry, BLS-proxy & FFT features.

    Breakdown (14 + 18 + 10 = 42):
    - 14: Global view moments, quantiles, valid fraction, OOT noise, dip-to-noise ratio.
    - 18: Local view dip depth, 5 symmetric profile zones, V-vs-U trapezoidal width ratios (3),
          ingress/egress slopes & asymmetry (4), local moments/validity/offset (5).
    - 10: Secondary eclipse & odd-even dip proxies (2), boxcar matched-filter SNRs across
          widths {11, 25, 51, 101} (4), top-3 normalized FFT peak powers + dominant freq (4).
    """
    gv = np.asarray(global_views, dtype=np.float64)
    gm = np.asarray(global_masks, dtype=np.float64) > 0.5
    lv = np.asarray(local_views, dtype=np.float64)
    lm = np.asarray(local_masks, dtype=np.float64) > 0.5
    if gv.ndim == 1:
        gv, gm, lv, lm = gv[None, :], gm[None, :], lv[None, :], lm[None, :]

    n = gv.shape[0]
    feats = np.zeros((n, 42), dtype=np.float32)

    for i in range(n):
        g = gv[i]
        m_g = gm[i]
        l = lv[i]
        m_l = lm[i]

        g_valid = g[m_g] if np.any(m_g) else g
        g_med = float(np.median(g_valid))
        g_mad = float(1.4826 * np.median(np.abs(g_valid - g_med)))
        g_std = float(g_valid.std())
        g_sk = float(skew(g_valid)) if g_std > 1e-6 else 0.0
        g_ku = float(kurtosis(g_valid)) if g_std > 1e-6 else 0.0
        p01, p05, p95 = np.percentile(g_valid, [1.0, 5.0, 95.0])
        # Out-of-transit region away from center (phase 0 at index 1000)
        oot_mask = m_g.copy()
        oot_mask[880:1120] = False
        oot_vals = g[oot_mask] if np.any(oot_mask) else g_valid
        oot_std = float(max(oot_vals.std(), 1e-6))
        dip_snr = float((g_med - float(g_valid.min())) / oot_std)

        f14 = [
            float(g_valid.mean()), g_std, g_med, g_mad, g_sk, g_ku,
            float(g_valid.min()), float(p01), float(p05), float(p95), float(g_valid.max()),
            float(m_g.mean()), oot_std, dip_snr,
        ]

        # 18 local transit geometry stats (201 bins centered at index 100)
        l_valid = l[m_l] if np.any(m_l) else l
        center_slice = l[90:111]
        wings = np.concatenate([l[:40], l[-40:]])
        wing_med = float(np.median(wings))
        center_min = float(center_slice.min())
        center_depth = max(wing_med - center_min, 1e-6)

        # 5 symmetric zone medians across local transit window
        zone_edges = [0, 40, 80, 121, 161, 201]
        zones = [float(np.median(l[zone_edges[k] : zone_edges[k + 1]])) for k in range(5)]

        # V-vs-U trapezoidal shape: fractional width below 25%, 50%, 75% of depth
        rel_drop = (wing_med - l) / center_depth
        w25 = float(np.mean(rel_drop >= 0.25))
        w50 = float(np.mean(rel_drop >= 0.50))
        w75 = float(np.mean(rel_drop >= 0.75))
        v_vs_u = [w75 / max(w25, 1e-3), w50 / max(w25, 1e-3), w75]

        # Ingress (left 60..100) vs Egress (right 100..140) slopes & mirror asymmetry
        ingress_slope = float((l[100] - l[70]) / 30.0)
        egress_slope = float((l[130] - l[100]) / 30.0)
        mirror_asym = float(np.mean(np.abs(l[:100] - l[200:100:-1])))
        slope_asym = float(abs(ingress_slope + egress_slope))

        l_std = float(l_valid.std())
        l_sk = float(skew(l_valid)) if l_std > 1e-6 else 0.0
        l_ku = float(kurtosis(l_valid)) if l_std > 1e-6 else 0.0
        min_offset = float((int(np.argmin(l)) - 100) / 100.0)

        f18 = (
            [center_depth]
            + zones
            + v_vs_u
            + [ingress_slope, egress_slope, mirror_asym, slope_asym]
            + [float(m_l.mean()), l_sk, l_ku, float(wing_med - float(center_slice.mean())), min_offset]
        )

        # 10 secondary eclipse, multi-width boxcar BLS proxy & FFT peaks
        sec_region = np.concatenate([g[:80], g[-80:]])
        sec_depth = float(max(0.0, g_med - float(np.percentile(sec_region, 5.0))))
        sec_ratio = float(sec_depth / max(center_depth, 1e-3))

        # Boxcar matched-filter dip SNR at widths {11, 25, 51, 101}
        g_zero = np.where(m_g, g - g_med, 0.0)
        csum = np.concatenate([[0.0], np.cumsum(g_zero)])
        box_snrs: list[float] = []
        for bw in (11, 25, 51, 101):
            win_means = (csum[bw:] - csum[:-bw]) / float(bw)
            box_snrs.append(float(max(0.0, -float(win_means.min())) * np.sqrt(bw) / oot_std))

        # Top-3 normalized FFT peak powers + dominant frequency index
        fft_mag = np.abs(np.fft.rfft(g_zero))[1:256]
        fft_norm = fft_mag / (float(fft_mag.sum()) + 1e-6)
        top3_idx = np.argsort(fft_norm)[::-1][:3]
        fft_feats = [float(fft_norm[idx]) for idx in top3_idx] + [float(top3_idx[0] / 255.0)]

        f10 = [sec_depth, sec_ratio] + box_snrs + fft_feats
        row = np.array(f14 + f18 + f10, dtype=np.float32)
        feats[i] = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

    return feats


# ---------------------------------------------------------------------------
# 3. LightGBM Training Entrypoints (Run R0)
# ---------------------------------------------------------------------------
def train_vision_lgbm(work_dir: str | Path | None = None) -> dict[str, Any]:
    """Train 350-D handcrafted morphology + LightGBM baseline on Galaxy10 DECaLS splits."""
    import lightgbm as lgb  # noqa: PLC0415 — Colab training dependency

    dirs = config.get_work_subdirs(work_dir)
    gz_dir = dirs["curated"] / "gz10"
    ckpt_dir = dirs["checkpoints"] / "r0_classic_baselines"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(gz_dir / "gz10_catalog.parquet")
    rgb = np.load(gz_dir / "gz10_rgb_uint8.npy", mmap_mode="r")

    kept = df["split"].isin(["train", "val", "test"]).to_numpy()
    df_k = df.loc[kept].reset_index(drop=True)
    x_all = extract_galaxy_handcrafted_features(rgb[kept])
    y_all = df_k["label"].to_numpy(dtype=np.int64)
    sp = df_k["split"].to_numpy(dtype=str)

    tr, va, te = sp == "train", sp == "val", sp == "test"
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(config.GZ10_CLASS_NAMES),
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=config.SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        x_all[tr],
        y_all[tr],
        eval_set=[(x_all[va], y_all[va])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    t0 = time.perf_counter()
    test_probs = clf.predict_proba(x_all[te])
    elapsed = max(time.perf_counter() - t0, 1e-6)
    throughput = float(x_all[te].shape[0] / elapsed)

    metrics = compute_classification_metrics(y_all[te], test_probs)
    metrics["model"] = "HOG/CAS + LightGBM"
    metrics["paradigm"] = "classic_ml"
    metrics["is_serving"] = False
    metrics["params_m"] = 0.0
    metrics["throughput_img_s"] = throughput
    metrics["best_iteration"] = int(clf.best_iteration_ or 500)

    clf.booster_.save_model(str(ckpt_dir / "vision_lgbm.txt"))
    np.save(ckpt_dir / "vision_lgbm_test_probs.npy", test_probs.astype(np.float32))
    (ckpt_dir / "vision_lgbm_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def train_transit_lgbm(work_dir: str | Path | None = None) -> dict[str, Any]:
    """Train 42-D transit/BLS/FFT + LightGBM baseline on TESS Star-ID splits."""
    import lightgbm as lgb  # noqa: PLC0415 — Colab training dependency

    dirs = config.get_work_subdirs(work_dir)
    tess_dir = dirs["curated"] / "tess"
    ckpt_dir = dirs["checkpoints"] / "r0_classic_baselines"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(tess_dir / "tess_catalog.parquet")
    gv = np.load(tess_dir / "tess_global_views_f32.npy", mmap_mode="r")
    gm = np.load(tess_dir / "tess_global_masks_u8.npy", mmap_mode="r")
    lv = np.load(tess_dir / "tess_local_views_f32.npy", mmap_mode="r")
    lm = np.load(tess_dir / "tess_local_masks_u8.npy", mmap_mode="r")

    x_all = extract_lightcurve_features(gv, gm, lv, lm)
    y_all = df["label"].to_numpy(dtype=np.int64)
    sp = df["split"].to_numpy(dtype=str)
    tr, va, te = sp == "train", sp == "val", sp == "test"

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(config.LC_CLASS_NAMES),
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=config.SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        x_all[tr],
        y_all[tr],
        eval_set=[(x_all[va], y_all[va])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    t0 = time.perf_counter()
    test_probs = clf.predict_proba(x_all[te])
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / max(int(te.sum()), 1)

    metrics = compute_transit_metrics(y_all[te], test_probs)
    metrics["model"] = "BLS + LightGBM Baseline"
    metrics["paradigm"] = "classic_ml"
    metrics["params_m"] = 0.0
    metrics["cpu_latency_ms"] = float(elapsed_ms)
    metrics["best_iteration"] = int(clf.best_iteration_ or 500)

    # Save full test-set probabilities (used later for Workspace 3 catalog verdicts)
    clf.booster_.save_model(str(ckpt_dir / "transit_lgbm.txt"))
    np.save(ckpt_dir / "transit_lgbm_test_probs.npy", test_probs.astype(np.float32))
    np.save(ckpt_dir / "transit_lgbm_all_probs.npy", clf.predict_proba(x_all).astype(np.float32))
    (ckpt_dir / "transit_lgbm_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run R0: Classical ML proof baselines (LightGBM).")
    parser.add_argument("--work-dir", type=str, default=None, help="Override COSMOSIGHT_WORK_DIR.")
    parser.add_argument("--task", choices=["all", "vision", "transit"], default="all")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out: dict[str, Any] = {}
    if args.task in ("all", "vision"):
        out["vision_lgbm"] = train_vision_lgbm(args.work_dir)
    if args.task in ("all", "transit"):
        out["transit_lgbm"] = train_transit_lgbm(args.work_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
