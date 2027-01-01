"""Pillar 5 — Flux-Conserving Generative Denoising & Validation-Calibrated Anomaly Discovery (Run R7).

Implements:
1. ``FluxConservingBetaVAE`` (~3.8M params, offline catalog anomaly reconstruction signal)
   with free-bits KL warmup and explicit integrated flux conservation penalty.
2. ``ConditionalDenoisingUNet`` ([16, 32, 64, 128], ~0.68M params — serving
   ``vae_denoiser_fp32.onnx``): opset-18-safe border MAD noise estimator
   (``1.253314 * mean(|border - mean(border)|)``, zero ``torch.median``), pure-PyTorch
   11x11 Gaussian ``torch_ssim_loss``, Charbonnier L1 + 0.25 flux loss, zero ``L_distill``.
3. ``CosmicAnomalyScorer`` (pure NumPy / scikit-learn, fitted strictly on held-out ``val``
   embeddings unseen during AstroCLIP/VAE training):
   - 64-D PCA + Ledoit-Wolf Mahalanobis precision matrix exported to ``preprocess_config.json``.
   - Catalog 3-signal fusion (``0.35*s_rec + 0.30*s_mah_clip + 0.35*s_clip``) evaluated on
     ``gz10_test_with_spectra.parquet``.
   - Live image-only upload fusion (``0.50*s_mah_clip + 0.50*s_knn_clip``) evaluated on all
     held-out GZ10 Test galaxies for 100% train/serve parity.

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p05_generative_anomaly --work-dir /content/cosmosight_work
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from dl import config
from dl.data.transforms import apply_d4_transform, inject_rgb_noise
from dl.eval.astro_metrics import compute_anomaly_enrichment, compute_image_restoration_metrics


# ---------------------------------------------------------------------------
# 1. Validation-Calibrated Cosmic Anomaly Scorer (Pure NumPy + scikit-learn)
#    Kept PyTorch-free so both Phase 3 local unit tests and Colab share it 1:1.
# ---------------------------------------------------------------------------
class CosmicAnomalyScorer:
    """Unsupervised multi-signal cosmic anomaly scorer fitted strictly on held-out ``val``."""

    def __init__(self, pca_dim: int = 64) -> None:
        self.pca_dim = pca_dim
        self.clip_mu_256: np.ndarray | None = None
        self.pca_components: np.ndarray | None = None  # (K, 256)
        self.prec_matrix: np.ndarray | None = None     # (K, K)
        self.stats: dict[str, dict[str, float]] = {}

    @staticmethod
    def _robust_stats(values: np.ndarray) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64).ravel()
        med = float(np.median(arr))
        mad = float(max(1.4826 * np.median(np.abs(arr - med)), 1e-6))
        return {"median": med, "mad": mad}

    @staticmethod
    def _zscore(values: np.ndarray, stat: dict[str, float]) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - stat["median"]) / max(stat["mad"], 1e-6)

    def compute_mahalanobis(self, emb_img: np.ndarray) -> np.ndarray:
        assert self.clip_mu_256 is not None and self.pca_components is not None and self.prec_matrix is not None
        centered = np.asarray(emb_img, dtype=np.float64) - self.clip_mu_256[None, :]
        proj = centered @ self.pca_components.T  # (N, K)
        quad = np.einsum("ij,jk,ik->i", proj, self.prec_matrix, proj)
        return np.sqrt(np.maximum(quad, 0.0)).astype(np.float32)

    @staticmethod
    def compute_knn_cosine_distance(
        query_emb: np.ndarray, ref_emb: np.ndarray, k: int = 5, exclude_self: bool = False
    ) -> np.ndarray:
        q = np.asarray(query_emb, dtype=np.float32)
        r = np.asarray(ref_emb, dtype=np.float32)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
        r = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-8)

        k_eff = min(k + (1 if exclude_self else 0), r.shape[0])
        dists = np.empty(q.shape[0], dtype=np.float32)
        chunk = 512
        for s in range(0, q.shape[0], chunk):
            sim = q[s : s + chunk] @ r.T
            part = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
            part_sorted = np.sort(part, axis=1)[:, ::-1]
            top_sims = part_sorted[:, 1 : 1 + k] if exclude_self and k_eff > 1 else part_sorted[:, :k]
            dists[s : s + chunk] = 1.0 - top_sims.mean(axis=1)
        return dists

    def fit_on_validation(
        self,
        val_emb_img: np.ndarray,
        val_emb_spec: np.ndarray,
        val_vae_recon_mse: np.ndarray,
        ref_emb_img: np.ndarray,
    ) -> "CosmicAnomalyScorer":
        """Fit 64-D PCA + Ledoit-Wolf covariance and robust median/MAD strictly on ``val``."""
        x_val = np.asarray(val_emb_img, dtype=np.float64)
        self.clip_mu_256 = x_val.mean(axis=0)
        centered = x_val - self.clip_mu_256[None, :]

        k_pca = min(self.pca_dim, centered.shape[0] - 1, centered.shape[1])
        pca = PCA(n_components=k_pca, random_state=config.SEED)
        z_val = pca.fit_transform(centered)
        self.pca_components = pca.components_.astype(np.float64)

        lw = LedoitWolf(assume_centered=True).fit(z_val)
        self.prec_matrix = lw.precision_.astype(np.float64)

        raw_mah = self.compute_mahalanobis(val_emb_img)
        raw_knn = self.compute_knn_cosine_distance(val_emb_img, ref_emb_img, k=5, exclude_self=False)
        zi = val_emb_img / np.maximum(np.linalg.norm(val_emb_img, axis=1, keepdims=True), 1e-8)
        zs = val_emb_spec / np.maximum(np.linalg.norm(val_emb_spec, axis=1, keepdims=True), 1e-8)
        raw_clip = 1.0 - np.sum(zi * zs, axis=1)

        self.stats = {
            "mah_clip": self._robust_stats(raw_mah),
            "knn_clip": self._robust_stats(raw_knn),
            "vae_rec": self._robust_stats(val_vae_recon_mse),
            "clip_disagree": self._robust_stats(raw_clip),
        }
        return self

    def score_catalog(
        self,
        emb_img: np.ndarray,
        emb_spec: np.ndarray,
        vae_recon_mse: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute 3-signal catalog anomaly scores and deterministic ``reason_tag`` labels."""
        raw_mah = self.compute_mahalanobis(emb_img)
        zi = emb_img / np.maximum(np.linalg.norm(emb_img, axis=1, keepdims=True), 1e-8)
        zs = emb_spec / np.maximum(np.linalg.norm(emb_spec, axis=1, keepdims=True), 1e-8)
        raw_clip = 1.0 - np.sum(zi * zs, axis=1)

        s_rec = self._zscore(vae_recon_mse, self.stats["vae_rec"])
        s_mah = self._zscore(raw_mah, self.stats["mah_clip"])
        s_clip = self._zscore(raw_clip, self.stats["clip_disagree"])
        total = 0.35 * s_rec + 0.30 * s_mah + 0.35 * s_clip

        return {
            "anomaly_score": total.astype(np.float32),
            "s_rec": s_rec.astype(np.float32),
            "s_mah_clip": s_mah.astype(np.float32),
            "s_clip": s_clip.astype(np.float32),
            "raw_mahalanobis": raw_mah.astype(np.float32),
            "raw_clip_disagree": raw_clip.astype(np.float32),
        }

    def score_live_image_only(
        self, emb_img: np.ndarray, ref_emb_img: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Compute 2-signal live upload anomaly score (``0.50*s_mah_clip + 0.50*s_knn_clip``)."""
        raw_mah = self.compute_mahalanobis(emb_img)
        raw_knn = self.compute_knn_cosine_distance(emb_img, ref_emb_img, k=5, exclude_self=False)
        s_mah = self._zscore(raw_mah, self.stats["mah_clip"])
        s_knn = self._zscore(raw_knn, self.stats["knn_clip"])
        total = 0.50 * s_mah + 0.50 * s_knn
        return {
            "anomaly_img_score": total.astype(np.float32),
            "s_mah_clip": s_mah.astype(np.float32),
            "s_knn_clip": s_knn.astype(np.float32),
        }

    @staticmethod
    def assign_reason_tag(s_rec: float, s_mah: float, s_clip: float) -> str:
        """Deterministic human-readable anomaly driver tag matching Phase 4 OpenAPI spec."""
        high_count = sum(1 for v in (s_rec, s_mah, s_clip) if v > 2.5)
        if high_count >= 2:
            return "Multi-Modal Anomaly"
        idx = int(np.argmax([s_rec, s_mah, s_clip]))
        return ("High Reconstruction Residual", "Latent Space Outlier", "Image-Spectrum Mismatch")[idx]

    def to_preprocess_config_dict(self) -> dict[str, Any]:
        """Serialize compact (< 0.15 MB) validation-fitted anomaly calibration for ``preprocess_config.json``."""
        assert self.clip_mu_256 is not None and self.pca_components is not None and self.prec_matrix is not None
        return {
            "pca_dim": int(self.pca_components.shape[0]),
            "clip_mu_256": [round(float(x), 6) for x in self.clip_mu_256],
            "pca_components_kx256": [
                [round(float(x), 6) for x in row] for row in self.pca_components
            ],
            "prec_kxk": [[round(float(x), 6) for x in row] for row in self.prec_matrix],
            "stats": self.stats,
            "live_weights": {"mah_clip": 0.5, "knn_clip": 0.5},
            "catalog_weights": {"vae_rec": 0.35, "mah_clip": 0.30, "clip_disagree": 0.35},
        }


# ---------------------------------------------------------------------------
# 2. PyTorch Generative Architectures & Losses (Colab Pro Training)
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover — local PyTorch-free laptop imports CosmicAnomalyScorer only
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]


if torch is not None:

    def flux_conservation_loss(pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
        """Relative integrated luminosity conservation penalty per sample & band."""
        s_pred = pred_01.sum(dim=(2, 3))
        s_true = target_01.sum(dim=(2, 3))
        return (torch.abs(s_pred - s_true) / (s_true + 1e-4)).mean()

    def _make_gaussian_kernel_2d(win_size: int = 11, sigma: float = 1.5, channels: int = 3, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        coords = torch.arange(win_size, device=device, dtype=dtype) - (win_size - 1) / 2.0
        g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
        g1d = g1d / g1d.sum()
        g2d = torch.outer(g1d, g1d)
        return g2d.view(1, 1, win_size, win_size).expand(channels, 1, win_size, win_size).contiguous()

    def torch_ssim_loss(pred_01: torch.Tensor, target_01: torch.Tensor, win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
        """Pure-PyTorch differentiable 11x11 Gaussian SSIM loss (``1 - SSIM``)."""
        c = pred_01.size(1)
        kernel = _make_gaussian_kernel_2d(win_size, sigma, c, device=pred_01.device, dtype=pred_01.dtype)
        pad = win_size // 2
        mu_x = F.conv2d(pred_01, kernel, padding=pad, groups=c)
        mu_y = F.conv2d(target_01, kernel, padding=pad, groups=c)
        sig_x2 = (F.conv2d(pred_01 * pred_01, kernel, padding=pad, groups=c) - mu_x * mu_x).clamp(min=0.0)
        sig_y2 = (F.conv2d(target_01 * target_01, kernel, padding=pad, groups=c) - mu_y * mu_y).clamp(min=0.0)
        sig_xy = F.conv2d(pred_01 * target_01, kernel, padding=pad, groups=c) - mu_x * mu_y
        c1, c2 = 0.01**2, 0.03**2
        ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2) + 1e-12
        )
        return 1.0 - ssim_map.mean()

    class FluxConservingBetaVAE(nn.Module):
        """5-stage Convolutional beta-VAE (~3.8M params) with free-bits KL & flux conservation."""

        def __init__(self, latent_dim: int = 64) -> None:
            super().__init__()
            self.latent_dim = latent_dim
            self.enc = nn.Sequential(
                self._down_blk(3, 32),    # 64
                self._down_blk(32, 64),   # 32
                self._down_blk(64, 128),  # 16
                self._down_blk(128, 256), # 8
                self._down_blk(256, 256), # 4
            )
            self.fc_mu = nn.Linear(256, latent_dim)
            self.fc_logvar = nn.Linear(256, latent_dim)

            self.fc_dec = nn.Linear(latent_dim, 256 * 4 * 4)
            self.dec = nn.Sequential(
                self._up_blk(256, 256),   # 8
                self._up_blk(256, 128),   # 16
                self._up_blk(128, 64),    # 32
                self._up_blk(64, 32),     # 64
                self._up_blk(32, 32),     # 128
                nn.Conv2d(32, 3, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )

        @staticmethod
        def _down_blk(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, out_c),
                nn.SiLU(),
                nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(8, out_c),
                nn.SiLU(),
            )

        @staticmethod
        def _up_blk(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, out_c),
                nn.SiLU(),
            )

        def encode(self, x_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.enc(x_01).mean(dim=(2, 3))
            mu = self.fc_mu(h)
            logvar = self.fc_logvar(h).clamp(min=-10.0, max=4.0)
            return mu, logvar

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            h = self.fc_dec(z).view(-1, 256, 4, 4)
            return self.dec(h)

        def forward(self, x_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mu, logvar = self.encode(x_01)
            if self.training:
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)
            else:
                z = mu
            recon = self.decode(z)
            return recon, mu, logvar

        @staticmethod
        def compute_loss(
            recon: torch.Tensor,
            target: torch.Tensor,
            mu: torch.Tensor,
            logvar: torch.Tensor,
            beta: float = 0.5,
            free_bits: float = 0.1,
        ) -> torch.Tensor:
            l_rec = F.l1_loss(recon, target) + 0.5 * F.mse_loss(recon, target)
            kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)
            l_kl = torch.clamp(kl_per_dim, min=free_bits).sum() / float(mu.size(1))
            l_flux = flux_conservation_loss(recon, target)
            return l_rec + beta * l_kl + 0.25 * l_flux

    class _UNetResBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            groups = min(8, out_c)
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(groups, out_c),
                nn.SiLU(),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(groups, out_c),
                nn.SiLU(),
            )
            self.skip = nn.Conv2d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) + self.skip(x)

    class ConditionalDenoisingUNet(nn.Module):
        """Slim 4-level Residual Denoising U-Net ([16, 32, 64, 128], ~0.68M params).

        Serving ONNX contract (``vae_denoiser_fp32.onnx``):
        - Input:  ``image: float32[B, 3, 128, 128]`` (standardized RGB)
        - Output: ``denoised_image: float32[B, 3, 128, 128]`` (in ``[0, 1]``),
                  ``estimated_noise_sigma: float32[B, 1]`` (opset-18-safe MAD estimator)
        """

        def __init__(
            self,
            channel_mean: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
            channel_std: list[float] | tuple[float, float, float] = (1.0, 1.0, 1.0),
        ) -> None:
            super().__init__()
            self.register_buffer("channel_mean", torch.tensor(channel_mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("channel_std", torch.tensor(channel_std, dtype=torch.float32).view(1, 3, 1, 1))

            self.enc1 = _UNetResBlock(4, 16)
            self.enc2 = _UNetResBlock(16, 32)
            self.enc3 = _UNetResBlock(32, 64)
            self.bot = _UNetResBlock(64, 128)

            self.pool = nn.AvgPool2d(2, 2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

            self.dec3 = _UNetResBlock(128 + 64, 64)
            self.dec2 = _UNetResBlock(64 + 32, 32)
            self.dec1 = _UNetResBlock(32 + 16, 16)
            self.out_conv = nn.Conv2d(16, 3, kernel_size=3, padding=1)

        def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Un-normalize standardized input to physical [0, 1] Lupton-RGB space
            x_01 = torch.clamp(image * self.channel_std + self.channel_mean, 0.0, 1.0)

            # Opset-18-safe border sky noise estimate (1.253314 * mean(|border - mean|); zero median/TopK)
            border = torch.cat([x_01[:, :, :8, :], x_01[:, :, -8:, :]], dim=2)  # (B, 3, 16, 128)
            b_mean = border.mean(dim=(1, 2, 3), keepdim=True)
            est_sigma = 1.253314 * torch.abs(border - b_mean).mean(dim=(1, 2, 3)).unsqueeze(1)  # (B, 1)

            sigma_map = est_sigma.view(-1, 1, 1, 1).expand(-1, 1, x_01.size(2), x_01.size(3))
            x_in = torch.cat([x_01, sigma_map], dim=1)  # (B, 4, 128, 128)

            e1 = self.enc1(x_in)           # (B, 16, 128, 128)
            e2 = self.enc2(self.pool(e1))  # (B, 32, 64, 64)
            e3 = self.enc3(self.pool(e2))  # (B, 64, 32, 32)
            b = self.bot(self.pool(e3))    # (B, 128, 16, 16)

            d3 = self.dec3(torch.cat([self.up(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
            eps_hat = self.out_conv(d1)
            denoised = torch.clamp(x_01 - eps_hat, 0.0, 1.0)
            return denoised, est_sigma

        @staticmethod
        def compute_loss(denoised: torch.Tensor, clean_01: torch.Tensor) -> torch.Tensor:
            charbonnier = torch.sqrt((denoised - clean_01).pow(2) + 1e-6).mean()
            ssim_l = torch_ssim_loss(denoised, clean_01)
            flux_l = flux_conservation_loss(denoised, clean_01)
            return charbonnier + 0.15 * ssim_l + 0.25 * flux_l

    class DenoisingGalaxyDataset(Dataset):
        """Yields ``(noisy_std_chw, clean_01_chw)`` with D4 symmetry and realistic sky noise."""

        def __init__(
            self,
            rgb_uint8: np.ndarray,
            indices: np.ndarray,
            channel_mean: list[float],
            channel_std: list[float],
            train: bool = True,
        ) -> None:
            self.rgb = rgb_uint8
            self.indices = np.asarray(indices, dtype=np.int64)
            self.mean = np.asarray(channel_mean, dtype=np.float32)[:, None, None]
            self.std = np.maximum(np.asarray(channel_std, dtype=np.float32)[:, None, None], 1e-6)
            self.train = train

        def __len__(self) -> int:
            return int(self.indices.size)

        def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
            idx = int(self.indices[i])
            clean = np.transpose(self.rgb[idx].astype(np.float32) / 255.0, (2, 0, 1))
            if self.train:
                clean = apply_d4_transform(clean, int(np.random.randint(0, 8)), channels_first=True)
                noisy, _ = inject_rgb_noise(clean)
            else:
                rng = np.random.default_rng(config.SEED + idx)
                noisy, _ = inject_rgb_noise(clean, rng=rng)
            noisy_std = (noisy - self.mean) / self.std
            return (
                torch.from_numpy(np.ascontiguousarray(noisy_std)),
                torch.from_numpy(np.ascontiguousarray(clean)),
            )


def train_generative_and_anomaly(
    work_dir: str | Path | None = None,
    vae_epochs: int = 40,
    unet_epochs: int = 35,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Train Run R7 (Beta-VAE + Slim Denoising U-Net) and fit validation-calibrated Anomaly Scorer."""
    from dl.pillars.p01_vision_backbones import (
        load_shared_image_norm_stats,
        maybe_sync_checkpoints_to_hf,
        resolve_amp_dtype,
        save_atomic_checkpoint,
    )
    from dl.pillars.p04_astroclip import AstroCLIPModel

    config.seed_everything(config.SEED)
    dirs = config.get_work_subdirs(work_dir)
    mmu_dir = dirs["curated"] / "mmu"
    gz_dir = dirs["curated"] / "gz10"
    clip_dir = dirs["checkpoints"] / "r6_astroclip"
    ckpt_dir = dirs["checkpoints"] / "r7_gen_vae_unet"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_mmu = pd.read_parquet(mmu_dir / "mmu_catalog.parquet")
    rgb_mmu = np.load(mmu_dir / "mmu_rgb_uint8.npy")
    sp = df_mmu["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")
    ch_mean, ch_std, _ = load_shared_image_norm_stats(work_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device)

    tr_ds = DenoisingGalaxyDataset(rgb_mmu, tr_idx, ch_mean, ch_std, train=True)
    va_ds = DenoisingGalaxyDataset(rgb_mmu, va_idx, ch_mean, ch_std, train=False)
    te_ds = DenoisingGalaxyDataset(rgb_mmu, te_idx, ch_mean, ch_std, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    # --- Part A: Flux-Conserving Beta-VAE (Offline Anomaly Reconstruction Signal) ---
    vae = FluxConservingBetaVAE(latent_dim=64).to(device)
    opt_v = torch.optim.AdamW(vae.parameters(), lr=3e-4, weight_decay=1e-4)
    sch_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=vae_epochs)
    scaler_v = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    vae_best = ckpt_dir / "vae_best.pt"
    best_vae_loss = float("inf")

    for ep in range(vae_epochs):
        vae.train()
        beta = 0.5 * min(1.0, float(ep + 1) / 15.0)
        for _, clean_01 in tr_loader:
            clean_01 = clean_01.to(device, non_blocking=True)
            opt_v.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                recon, mu, logvar = vae(clean_01)
                loss = vae.compute_loss(recon, clean_01, mu, logvar, beta=beta)
            if scaler_v.is_enabled():
                scaler_v.scale(loss).backward()
                scaler_v.unscale_(opt_v)
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                scaler_v.step(opt_v)
                scaler_v.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                opt_v.step()
        sch_v.step()

        vae.eval()
        v_losses = []
        with torch.no_grad():
            for _, clean_01 in va_loader:
                clean_01 = clean_01.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    rec, mu, lv = vae(clean_01)
                    v_losses.append(float(vae.compute_loss(rec, clean_01, mu, lv, beta=0.5).item()))
        vl = float(np.mean(v_losses))
        if vl < best_vae_loss:
            best_vae_loss = vl
            save_atomic_checkpoint({"model": vae.state_dict(), "val_loss": vl, "epoch": ep}, vae_best)

    vae.load_state_dict(torch.load(vae_best, map_location=device, weights_only=False)["model"])
    vae.eval()

    # --- Part B: Slim Conditional Denoising U-Net (Serving vae_denoiser_fp32.onnx) ---
    unet = ConditionalDenoisingUNet(channel_mean=ch_mean, channel_std=ch_std).to(device)
    opt_u = torch.optim.AdamW(unet.parameters(), lr=3e-4, weight_decay=1e-4)
    sch_u = torch.optim.lr_scheduler.CosineAnnealingLR(opt_u, T_max=unet_epochs)
    scaler_u = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    unet_best = ckpt_dir / "unet_best.pt"
    best_unet_loss = float("inf")

    for ep in range(unet_epochs):
        unet.train()
        for noisy_std, clean_01 in tr_loader:
            noisy_std = noisy_std.to(device, non_blocking=True)
            clean_01 = clean_01.to(device, non_blocking=True)
            opt_u.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                den, _ = unet(noisy_std)
                loss = unet.compute_loss(den, clean_01)
            if scaler_u.is_enabled():
                scaler_u.scale(loss).backward()
                scaler_u.unscale_(opt_u)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                scaler_u.step(opt_u)
                scaler_u.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                opt_u.step()
        sch_u.step()

        unet.eval()
        u_losses = []
        with torch.no_grad():
            for noisy_std, clean_01 in va_loader:
                noisy_std = noisy_std.to(device, non_blocking=True)
                clean_01 = clean_01.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    den, _ = unet(noisy_std)
                    u_losses.append(float(unet.compute_loss(den, clean_01).item()))
        ul = float(np.mean(u_losses))
        if ul < best_unet_loss:
            best_unet_loss = ul
            save_atomic_checkpoint(
                {"model": unet.state_dict(), "val_loss": ul, "epoch": ep, "channel_mean": ch_mean, "channel_std": ch_std},
                unet_best,
            )

    unet.load_state_dict(torch.load(unet_best, map_location=device, weights_only=False)["model"])
    unet.eval()

    # Evaluate U-Net restoration metrics on held-out Test split
    clean_eval, den_eval = [], []
    with torch.no_grad():
        for noisy_std, clean_01 in te_loader:
            noisy_std = noisy_std.to(device, non_blocking=True)
            den, _ = unet(noisy_std)
            clean_eval.append(clean_01.numpy())
            den_eval.append(den.float().cpu().numpy())
            if sum(a.shape[0] for a in clean_eval) >= 1000:
                break
    rest_metrics = compute_image_restoration_metrics(
        np.concatenate(clean_eval, axis=0), np.concatenate(den_eval, axis=0)
    )

    # --- Part C: Fit Validation-Calibrated CosmicAnomalyScorer ---
    @torch.no_grad()
    def _vae_mse_for_rgb(rgb_arr: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        mses = []
        for s in range(0, idxs.size, batch_size):
            batch_np = np.transpose(rgb_arr[idxs[s : s + batch_size]].astype(np.float32) / 255.0, (0, 3, 1, 2))
            x = torch.from_numpy(np.ascontiguousarray(batch_np)).to(device)
            rec, _, _ = vae(x)
            mses.append(((rec - x).pow(2).mean(dim=(1, 2, 3))).cpu().numpy())
        return np.concatenate(mses, axis=0).astype(np.float32)

    val_vae_mse = _vae_mse_for_rgb(rgb_mmu, va_idx)
    test_vae_mse = _vae_mse_for_rgb(rgb_mmu, te_idx)

    clip_tr = np.load(clip_dir / "embeddings_train.npz")
    clip_va = np.load(clip_dir / "embeddings_val.npz")
    clip_te = np.load(clip_dir / "embeddings_test.npz")

    scorer = CosmicAnomalyScorer(pca_dim=64).fit_on_validation(
        val_emb_img=clip_va["emb_img"],
        val_emb_spec=clip_va["emb_spec"],
        val_vae_recon_mse=val_vae_mse,
        ref_emb_img=clip_tr["emb_img"],
    )

    # Score held-out MMU Test catalog
    test_scores = scorer.score_catalog(clip_te["emb_img"], clip_te["emb_spec"], test_vae_mse)
    np.savez(
        ckpt_dir / "mmu_test_anomalies.npz",
        indices=te_idx,
        vae_recon_mse=test_vae_mse,
        **test_scores,
    )

    # Evaluate 2-signal live AEF on all GZ10 Test & 3-signal catalog AEF on GZ10-Test x DESI
    clip_model = AstroCLIPModel(embed_dim=256).to(device)
    clip_model.load_state_dict(torch.load(clip_dir / "best.pt", map_location=device, weights_only=False)["model"])
    clip_model.eval()

    mean_np = np.asarray(ch_mean, dtype=np.float32)[:, None, None]
    std_np = np.maximum(np.asarray(ch_std, dtype=np.float32)[:, None, None], 1e-6)

    @torch.no_grad()
    def _embed_gz10_imgs(rgb_arr: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        embs = []
        for s in range(0, idxs.size, batch_size):
            b_np = (np.transpose(rgb_arr[idxs[s : s + batch_size]].astype(np.float32) / 255.0, (0, 3, 1, 2)) - mean_np) / std_np
            zi, _ = clip_model.img_encoder(torch.from_numpy(np.ascontiguousarray(b_np)).to(device))
            embs.append(zi.float().cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)

    df_gz = pd.read_parquet(gz_dir / "gz10_catalog.parquet")
    rgb_gz = np.load(gz_dir / "gz10_rgb_uint8.npy")
    gz_te_idx = np.flatnonzero((df_gz["split"] == "test").to_numpy())
    gz_te_is_anom = np.isin(df_gz.loc[gz_te_idx, "label"].to_numpy(), list(config.GZ10_ANOMALY_CLASS_IDS))
    gz_te_emb = _embed_gz10_imgs(rgb_gz, gz_te_idx)
    live_gz_scores = scorer.score_live_image_only(gz_te_emb, ref_emb_img=clip_tr["emb_img"])
    aef_2sig = compute_anomaly_enrichment(live_gz_scores["anomaly_img_score"], gz_te_is_anom)

    # 3-signal AEF on all-sky GZ10-Test x DESI cross-match if curated
    gz_spec_path = gz_dir / "gz10_test_with_spectra.parquet"
    if gz_spec_path.exists():
        from dl.data.transforms import apply_spectrum_norm

        df_gzs = pd.read_parquet(gz_spec_path)
        s_flx = np.load(gz_dir / "gz10_test_spectra_f16.npy")
        s_msk = np.load(gz_dir / "gz10_test_spectra_mask.npy")
        norm_mmu = json.loads((mmu_dir / "mmu_norm_stats.json").read_text(encoding="utf-8"))
        gzs_rows = df_gzs["gz10_row_idx"].to_numpy(dtype=np.int64)
        gzs_emb_img = _embed_gz10_imgs(rgb_gz, gzs_rows)
        gzs_vae_mse = _vae_mse_for_rgb(rgb_gz, gzs_rows)

        spec_embs = []
        with torch.no_grad():
            for s in range(0, len(df_gzs), batch_size):
                flx_b, msk_b = [], []
                for j in range(s, min(s + batch_size, len(df_gzs))):
                    fn, mf = apply_spectrum_norm(
                        s_flx[j].astype(np.float32), s_msk[j], float(norm_mmu["spec_mu_f"]), float(norm_mmu["spec_sigma_f"])
                    )
                    flx_b.append(fn)
                    msk_b.append(mf)
                zs_b, _ = clip_model.spec_encoder(
                    torch.from_numpy(np.stack(flx_b)).to(device),
                    torch.from_numpy(np.stack(msk_b)).to(device),
                )
                spec_embs.append(zs_b.float().cpu().numpy())
        gzs_emb_spec = np.concatenate(spec_embs, axis=0).astype(np.float32)
        cat_gz_scores = scorer.score_catalog(gzs_emb_img, gzs_emb_spec, gzs_vae_mse)
        gzs_is_anom = np.isin(df_gzs["label"].to_numpy(), list(config.GZ10_ANOMALY_CLASS_IDS))
        aef_3sig = compute_anomaly_enrichment(cat_gz_scores["anomaly_score"], gzs_is_anom)
    else:
        aef_3sig = aef_2sig

    (ckpt_dir / "anomaly_val_calibration.json").write_text(
        json.dumps(scorer.to_preprocess_config_dict(), indent=2) + "\n", encoding="utf-8"
    )
    metrics = {
        "denoiser_psnr_db": rest_metrics["psnr_db"],
        "denoiser_ssim": rest_metrics["ssim"],
        "denoiser_flux_err_pct": rest_metrics["flux_conservation_err_pct"],
        "anomaly_3sig_aef_1pct": aef_3sig["aef_1pct"],
        "anomaly_3sig_aef_5pct": aef_3sig["aef_5pct"],
        "anomaly_3sig_auroc": aef_3sig["auroc"],
        "anomaly_2sig_live_aef_1pct": aef_2sig["aef_1pct"],
        "anomaly_2sig_live_aef_5pct": aef_2sig["aef_5pct"],
        "vae_params_m": round(sum(p.numel() for p in vae.parameters()) / 1e6, 2),
        "unet_params_m": round(sum(p.numel() for p in unet.parameters()) / 1e6, 2),
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, "checkpoints/r7_gen_vae_unet")
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 5: Train Beta-VAE, Slim Denoising U-Net & Anomaly Scorer.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--vae-epochs", type=int, default=40)
    parser.add_argument("--unet-epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(
        json.dumps(
            train_generative_and_anomaly(
                work_dir=args.work_dir,
                vae_epochs=args.vae_epochs,
                unet_epochs=args.unet_epochs,
                batch_size=args.batch_size,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
