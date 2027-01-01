"""Astrophysics and deep-learning evaluation metrics for CosmoSight.

Pure NumPy / SciPy / scikit-learn implementation (zero PyTorch dependency)
so all metric functions can be verified locally in Python 3.12 and shared
identically across Phases 2, 3, and 4.

Metric families:
1. Vision morphology classification (Macro-F1, Top-1, Rare-Merger PR-AUC, ECE/NLL/Brier).
2. Exoplanet transit vetting (Planet PR-AUC, ROC-AUC, exact conservative Recall@1%FPR, Macro-F1).
3. Cross-modal retrieval (I2S / S2I Recall@1/5/10 and Median Rank).
4. Spectroscopic/photometric redshift accuracy (sigma_NMAD, catastrophic outlier rate, bias, R2).
5. Redshift posterior calibration (truncated CDF PIT/SBC, KS, W1, 90% HDI coverage & sharpness,
   bimodality fraction, NLL, CRPS).
6. Image restoration (PSNR, 11x11 Gaussian SSIM, integrated flux conservation error %).
7. Unsupervised cosmic anomaly enrichment (AEF@1%, AEF@5%, AUROC, PR-AUC).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from scipy.stats import kstest, wasserstein_distance
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    r2_score,
    roc_auc_score,
    roc_curve,
)

from dl import config


# ---------------------------------------------------------------------------
# 1. Calibration (ECE, NLL, Brier) & Vision Morphology Metrics
# ---------------------------------------------------------------------------
def compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute 15-bin Expected Calibration Error (ECE), NLL, and multi-class Brier score."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != y.size:
        raise ValueError(f"Expected probs (N, C) matching y_true ({y.size},), got {p.shape}")

    p = np.clip(p, 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)

    conf = p.max(axis=1)
    preds = p.argmax(axis=1)
    acc = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        in_bin = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))

    nll = float(-np.mean(np.log(p[np.arange(y.size), y])))
    onehot = np.zeros_like(p)
    onehot[np.arange(y.size), y] = 1.0
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    return {"ece": float(ece), "nll": nll, "brier": brier}


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    rare_class_ids: tuple[int, ...] = config.GZ10_ANOMALY_CLASS_IDS,
) -> dict[str, Any]:
    """Evaluate 10-class galaxy morphology predictions (Macro-F1, Top-1, Rare-Merger PR-AUC, ECE)."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64)
    preds = p.argmax(axis=1)

    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    top1_acc = float(np.mean(preds == y))
    per_class = f1_score(y, preds, average=None, labels=list(range(p.shape[1])), zero_division=0)

    rare_set = set(rare_class_ids)
    y_rare = np.isin(y, list(rare_set)).astype(np.int64)
    p_rare = p[:, list(rare_class_ids)].sum(axis=1)
    merger_pr_auc = (
        float(average_precision_score(y_rare, p_rare))
        if 0 < int(y_rare.sum()) < y_rare.size
        else float("nan")
    )

    cal = compute_ece(y, p)
    return {
        "macro_f1": macro_f1,
        "top1_acc": top1_acc,
        "merger_pr_auc": merger_pr_auc,
        "ece": cal["ece"],
        "nll": cal["nll"],
        "brier": cal["brier"],
        "per_class_f1": [float(x) for x in per_class],
    }


# ---------------------------------------------------------------------------
# 2. Exoplanet Transit Vetting Metrics (Recall @ 1% FPR)
# ---------------------------------------------------------------------------
def compute_transit_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    planet_class_id: int = 0,
    fpr_limit: float = 0.01,
) -> dict[str, float]:
    """Compute Planet PR-AUC, ROC-AUC, exact conservative Recall@1%FPR, and 3-class Macro-F1."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64)
    preds = p.argmax(axis=1)

    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    y_bin = (y == planet_class_id).astype(np.int64)
    p_planet = p[:, planet_class_id]

    if 0 < int(y_bin.sum()) < y_bin.size:
        pr_auc = float(average_precision_score(y_bin, p_planet))
        roc_auc = float(roc_auc_score(y_bin, p_planet))
        fpr, tpr, _ = roc_curve(y_bin, p_planet)
        # Conservative step-function maximum TPR where FPR <= 0.01 (never optimistic interpolation)
        valid = fpr <= fpr_limit + 1e-12
        recall_1pct = float(tpr[valid].max()) if np.any(valid) else 0.0
    else:
        pr_auc = float("nan")
        roc_auc = float("nan")
        recall_1pct = float("nan")

    cal = compute_ece(y, p)
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "recall_at_1pct_fpr": recall_1pct,
        "macro_f1": macro_f1,
        "ece": cal["ece"],
        "nll": cal["nll"],
    }


# ---------------------------------------------------------------------------
# 3. Cross-Modal AstroCLIP Retrieval Metrics
# ---------------------------------------------------------------------------
def compute_retrieval_metrics(
    emb_img: np.ndarray,
    emb_spec: np.ndarray,
) -> dict[str, float]:
    """Evaluate symmetric Image->Spectrum (I2S) and Spectrum->Image (S2I) retrieval."""
    zi = np.asarray(emb_img, dtype=np.float64)
    zs = np.asarray(emb_spec, dtype=np.float64)
    zi = zi / np.maximum(np.linalg.norm(zi, axis=1, keepdims=True), 1e-8)
    zs = zs / np.maximum(np.linalg.norm(zs, axis=1, keepdims=True), 1e-8)

    sim = zi @ zs.T  # (N, N)
    n = sim.shape[0]
    diag = np.diag(sim)[:, None]

    # 1-indexed rank: count how many strictly higher similarities + 1
    i2s_ranks = (sim > diag).sum(axis=1) + 1
    s2i_ranks = (sim.T > diag).sum(axis=1) + 1

    return {
        "i2s_recall_at_1": float(np.mean(i2s_ranks <= 1)),
        "i2s_recall_at_5": float(np.mean(i2s_ranks <= 5)),
        "i2s_recall_at_10": float(np.mean(i2s_ranks <= 10)),
        "i2s_med_rank": float(np.median(i2s_ranks)),
        "s2i_recall_at_1": float(np.mean(s2i_ranks <= 1)),
        "s2i_recall_at_5": float(np.mean(s2i_ranks <= 5)),
        "s2i_recall_at_10": float(np.mean(s2i_ranks <= 10)),
        "s2i_med_rank": float(np.median(s2i_ranks)),
        "n_pairs": float(n),
    }


# ---------------------------------------------------------------------------
# 4. Astrophysical Redshift Accuracy Metrics (sigma_NMAD & Outlier Rate)
# ---------------------------------------------------------------------------
def compute_redshift_metrics(z_true: np.ndarray, z_pred: np.ndarray) -> dict[str, float]:
    """Compute sigma_NMAD, catastrophic outlier rate (|dz|/(1+z) > 0.15), bias, R2, MAE, RMSE."""
    zt = np.asarray(z_true, dtype=np.float64).ravel()
    zp = np.asarray(z_pred, dtype=np.float64).ravel()
    delta = (zp - zt) / (1.0 + zt)
    bias = float(np.median(delta))
    sigma_nmad = float(1.4826 * np.median(np.abs(delta - bias)))
    outlier_rate_pct = float(100.0 * np.mean(np.abs(delta) > 0.15))
    err = zp - zt
    return {
        "sigma_nmad": sigma_nmad,
        "outlier_rate_pct": outlier_rate_pct,
        "bias": bias,
        "r2": float(r2_score(zt, zp)) if zt.size >= 2 else float("nan"),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


# ---------------------------------------------------------------------------
# 5. Redshift Posterior Calibration (Truncated PIT/SBC, 90% HDI, Bimodality, CRPS)
# ---------------------------------------------------------------------------
def compute_hdi_intervals(
    z_grid: np.ndarray,
    pdf: np.ndarray,
    cred_mass: float = 0.90,
) -> list[list[float]]:
    """Compute Highest Density Interval(s) as merged contiguous ``[[lo, hi], ...]``."""
    zg = np.asarray(z_grid, dtype=np.float64)
    p = np.maximum(np.asarray(pdf, dtype=np.float64), 0.0)
    dz = float(zg[1] - zg[0]) if zg.size > 1 else config.Z_GRID_DZ
    masses = p * dz
    total = float(masses.sum())
    if total <= 0.0:
        return [[float(zg[0]), float(zg[-1])]]
    masses = masses / total

    order = np.argsort(p)[::-1]
    cum = np.cumsum(masses[order])
    cutoff = int(np.searchsorted(cum, cred_mass)) + 1
    selected = np.zeros(zg.size, dtype=bool)
    selected[order[: min(cutoff, zg.size)]] = True

    intervals: list[list[float]] = []
    half = 0.5 * dz
    in_seg = False
    seg_start = 0
    for idx, flag in enumerate(selected):
        if flag and not in_seg:
            seg_start = idx
            in_seg = True
        elif not flag and in_seg:
            intervals.append([float(max(zg[0] - half, zg[seg_start] - half)), float(zg[idx - 1] + half)])
            in_seg = False
    if in_seg:
        intervals.append([float(max(zg[0] - half, zg[seg_start] - half)), float(zg[-1] + half)])
    return intervals


def detect_posterior_modes(
    z_grid: np.ndarray,
    pdf: np.ndarray,
    min_rel_height: float = config.BIMODAL_MIN_REL_HEIGHT,
    min_sep_z: float = config.BIMODAL_MIN_SEP_Z,
) -> list[dict[str, float]]:
    """Detect local posterior modes above ``min_rel_height * max(pdf)`` separated by ``min_sep_z``."""
    zg = np.asarray(z_grid, dtype=np.float64)
    p = np.asarray(pdf, dtype=np.float64)
    peak_val = float(p.max())
    if peak_val <= 0.0 or zg.size < 3:
        return []

    thresh = min_rel_height * peak_val
    cands: list[tuple[float, float]] = []
    for i in range(zg.size):
        left = p[i - 1] if i > 0 else -1.0
        right = p[i + 1] if i < zg.size - 1 else -1.0
        if p[i] >= left and p[i] >= right and p[i] >= thresh:
            cands.append((float(p[i]), float(zg[i])))

    # Greedy non-maximum suppression by density
    cands.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, float]] = []
    for dens, z_pos in cands:
        if all(abs(z_pos - z_prev) >= min_sep_z for _, z_prev in kept):
            kept.append((dens, z_pos))
    return [{"z": round(z_pos, 5), "density": round(dens, 5)} for dens, z_pos in kept]


def compute_posterior_calibration(
    z_true: np.ndarray,
    z_grid: np.ndarray,
    pdfs: np.ndarray,
    components_pi: np.ndarray | None = None,
    components_mu: np.ndarray | None = None,
    components_sigma: np.ndarray | None = None,
    z_min: float = config.Z_GRID_MIN,
    z_max: float = config.Z_GRID_MAX,
    n_pit_bins: int = 20,
) -> dict[str, Any]:
    """Evaluate MDN posterior calibration: PIT/SBC, KS, W1, 90% HDI coverage & sharpness, NLL, CRPS."""
    zt = np.asarray(z_true, dtype=np.float64).ravel()
    zg = np.asarray(z_grid, dtype=np.float64).ravel()
    p = np.maximum(np.asarray(pdfs, dtype=np.float64), 0.0)
    n = zt.size
    dz = float(zg[1] - zg[0])

    # Normalize gridded PDFs to unit integral over [z_min, z_max]
    norm = np.maximum(p.sum(axis=1, keepdims=True) * dz, 1e-12)
    p = p / norm

    # Exact truncated Gaussian-mixture CDF when mixture parameters are available
    if components_pi is not None and components_mu is not None and components_sigma is not None:
        pi = np.asarray(components_pi, dtype=np.float64)
        mu = np.asarray(components_mu, dtype=np.float64)
        sig = np.maximum(np.asarray(components_sigma, dtype=np.float64), 1e-5)
        f_lo = ndtr((z_min - mu) / sig)
        f_hi = ndtr((z_max - mu) / sig)
        denom = np.maximum(f_hi - f_lo, 1e-7)
        f_zt = np.clip((ndtr((zt[:, None] - mu) / sig) - f_lo) / denom, 0.0, 1.0)
        pit = np.clip(np.sum(pi * f_zt, axis=1), 0.0, 1.0)
    else:
        cdf_grid = np.cumsum(p * dz, axis=1)
        cdf_grid = np.clip(cdf_grid / np.maximum(cdf_grid[:, -1:], 1e-12), 0.0, 1.0)
        pit = np.array([float(np.interp(zt[i], zg, cdf_grid[i])) for i in range(n)], dtype=np.float64)

    hist_dens, bin_edges = np.histogram(pit, bins=n_pit_bins, range=(0.0, 1.0), density=True)
    ks_res = kstest(pit, "uniform")
    uniform_ref = np.linspace(0.5 / max(n, 1), 1.0 - 0.5 / max(n, 1), max(n, 1))
    w1 = float(wasserstein_distance(pit, uniform_ref))

    covered = 0
    widths: list[float] = []
    bimodal = 0
    nlls: list[float] = []
    crps_vals: list[float] = []

    for i in range(n):
        intervals = compute_hdi_intervals(zg, p[i], cred_mass=0.90)
        in_hdi = any(lo <= zt[i] <= hi for lo, hi in intervals)
        covered += int(in_hdi)
        widths.append(sum(hi - lo for lo, hi in intervals))
        modes = detect_posterior_modes(zg, p[i])
        if len(modes) >= 2:
            bimodal += 1

        p_at_zt = float(np.interp(zt[i], zg, p[i]))
        nlls.append(-np.log(max(p_at_zt, 1e-12)))

        cdf_i = np.clip(np.cumsum(p[i] * dz), 0.0, 1.0)
        step_i = (zg >= zt[i]).astype(np.float64)
        crps_vals.append(float(np.sum((cdf_i - step_i) ** 2) * dz))

    return {
        "nll": float(np.mean(nlls)),
        "crps": float(np.mean(crps_vals)),
        "coverage_90_pct": float(100.0 * covered / max(n, 1)),
        "hdi90_sharpness": float(np.mean(widths)),
        "bimodal_fraction_pct": float(100.0 * bimodal / max(n, 1)),
        "pit_ks_stat": float(ks_res.statistic),
        "pit_ks_pvalue": float(ks_res.pvalue),
        "pit_w1": w1,
        "pit_bin_edges": [float(x) for x in bin_edges],
        "pit_bin_densities": [float(x) for x in hist_dens],
    }


# ---------------------------------------------------------------------------
# 6. Image Restoration Metrics (PSNR, Gaussian 11x11 SSIM, Flux Conservation)
# ---------------------------------------------------------------------------
def _ssim_2d_gaussian(x: np.ndarray, y: np.ndarray, sigma: float = 1.5) -> float:
    """Compute Wang et al. (2004) Gaussian-window SSIM for two 2D images in ``[0, 1]``."""
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = gaussian_filter(x, sigma=sigma, truncate=3.5)
    mu_y = gaussian_filter(y, sigma=sigma, truncate=3.5)
    sig_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma, truncate=3.5) - mu_x * mu_x, 0.0)
    sig_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma, truncate=3.5) - mu_y * mu_y, 0.0)
    sig_xy = gaussian_filter(x * y, sigma=sigma, truncate=3.5) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_image_restoration_metrics(
    clean_rgb_01: np.ndarray,
    restored_rgb_01: np.ndarray,
) -> dict[str, float]:
    """Compute PSNR (dB), Gaussian SSIM, and integrated flux conservation error (%) in ``[0, 1]``."""
    c = np.clip(np.asarray(clean_rgb_01, dtype=np.float64), 0.0, 1.0)
    r = np.clip(np.asarray(restored_rgb_01, dtype=np.float64), 0.0, 1.0)
    if c.ndim == 3:
        c = c[None, ...]
        r = r[None, ...]
    # Normalize to (N, C, H, W)
    if c.shape[-1] == 3 and c.shape[1] != 3:
        c = np.transpose(c, (0, 3, 1, 2))
        r = np.transpose(r, (0, 3, 1, 2))

    mse_per = np.mean((c - r) ** 2, axis=(1, 2, 3))
    psnr_per = np.where(mse_per > 1e-12, 10.0 * np.log10(1.0 / np.maximum(mse_per, 1e-12)), 100.0)

    ssim_vals = [
        _ssim_2d_gaussian(c[i, ch], r[i, ch])
        for i in range(c.shape[0])
        for ch in range(c.shape[1])
    ]

    sum_c = c.sum(axis=(2, 3))
    sum_r = r.sum(axis=(2, 3))
    flux_err_pct = 100.0 * np.abs(sum_r - sum_c) / (sum_c + 1e-4)

    return {
        "psnr_db": float(np.mean(psnr_per)),
        "ssim": float(np.mean(ssim_vals)),
        "flux_conservation_err_pct": float(np.mean(flux_err_pct)),
    }


# ---------------------------------------------------------------------------
# 7. Unsupervised Cosmic Anomaly Enrichment Metrics (AEF@1%, AEF@5%)
# ---------------------------------------------------------------------------
def compute_anomaly_enrichment(
    anomaly_scores: np.ndarray,
    is_anomaly_truth: np.ndarray,
) -> dict[str, float]:
    """Compute Anomaly Enrichment Factor at top 1% and 5% plus unsupervised AUROC/PR-AUC.

    ``AEF@K% = (true anomaly fraction among top-K% scores) / (overall baseline anomaly fraction)``.
    """
    scores = np.asarray(anomaly_scores, dtype=np.float64).ravel()
    y = np.asarray(is_anomaly_truth, dtype=bool).ravel()
    n = scores.size
    base_rate = float(y.mean()) if n > 0 else 0.0

    order = np.argsort(scores)[::-1]
    y_sorted = y[order]

    def _aef(frac: float) -> float:
        if base_rate <= 0.0 or n == 0:
            return 0.0
        k = max(1, int(np.ceil(frac * n)))
        return float(y_sorted[:k].mean() / base_rate)

    if 0 < int(y.sum()) < n:
        auroc = float(roc_auc_score(y.astype(np.int64), scores))
        pr_auc = float(average_precision_score(y.astype(np.int64), scores))
    else:
        auroc = float("nan")
        pr_auc = float("nan")

    return {
        "aef_1pct": _aef(0.01),
        "aef_5pct": _aef(0.05),
        "auroc": auroc,
        "pr_auc": pr_auc,
        "baseline_rate": base_rate,
    }
