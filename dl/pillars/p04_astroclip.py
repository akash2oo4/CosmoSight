"""Pillar 4 — AstroCLIP Multimodal Contrastive Foundation Model (Run R6).

Aligns real multi-band DESI Legacy Survey galaxy cutouts (2D MAE-initialized ViT-Small)
and 1D DESI vacuum optical spectra (1,024 log-wavelength bins across 3800-9200 A) onto a
shared 256-D unit hypersphere via symmetric FP32 InfoNCE loss.

Exports:
- ``AstroCLIPImageEncoder`` (serving ``astroclip_img_int8.onnx``):
  ``image[B, 3, 128, 128] -> (embedding[B, 256], vit_attn_rollout[B, 8, 8])``
- ``AstroCLIPSpectrumEncoder`` (Colab parity + offline catalog embeddings):
  ``(flux[B, 1024], ivar_mask[B, 1024]) -> (embedding[B, 256], spectral_attn[B, 128])``
- Frozen-embedding redshift evaluation (zero-shot cosine kNN-15 & MLP probe) plus
  500-point deterministic ``redshift_scatter_sample`` for Workspace 4.

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p04_astroclip --work-dir /content/cosmosight_work
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dl import config
from dl.data.transforms import apply_d4_transform, apply_spectrum_norm
from dl.eval.astro_metrics import compute_redshift_metrics, compute_retrieval_metrics
from dl.pillars.p01_vision_backbones import (
    compute_vit_attention_rollout,
    maybe_sync_checkpoints_to_hf,
    patch_vit_for_explicit_attention,
    resolve_amp_dtype,
    save_atomic_checkpoint,
)
from dl.pillars.p02_exoplanet_seq import ExplicitTransformerBlock


# ---------------------------------------------------------------------------
# 1. Paired Image + 1D Optical Spectrum Dataset
# ---------------------------------------------------------------------------
class PairedGalaxySpectrumDataset(Dataset):
    """Returns standardized ``(image_chw, spec_flux_1024, spec_mask_1024, z_true)``."""

    def __init__(
        self,
        rgb_uint8: np.ndarray,
        spec_flux_f16: np.ndarray,
        spec_valid_mask: np.ndarray,
        redshifts: np.ndarray,
        indices: np.ndarray,
        channel_mean: list[float],
        channel_std: list[float],
        spec_mu: float,
        spec_sigma: float,
        train: bool = False,
    ) -> None:
        self.rgb = rgb_uint8
        self.spec_flux = spec_flux_f16
        self.spec_mask = spec_valid_mask
        self.z = np.asarray(redshifts, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = np.asarray(channel_mean, dtype=np.float32)[:, None, None]
        self.std = np.maximum(np.asarray(channel_std, dtype=np.float32)[:, None, None], 1e-6)
        self.spec_mu = float(spec_mu)
        self.spec_sigma = float(spec_sigma)
        self.train = train

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        idx = int(self.indices[i])
        img = np.transpose(self.rgb[idx].astype(np.float32) / 255.0, (2, 0, 1))
        if self.train:
            img = apply_d4_transform(img, int(np.random.randint(0, 8)), channels_first=True)
        img = (img - self.mean) / self.std

        flx_norm, msk_f32 = apply_spectrum_norm(
            self.spec_flux[idx].astype(np.float32),
            self.spec_mask[idx],
            self.spec_mu,
            self.spec_sigma,
        )
        return (
            torch.from_numpy(np.ascontiguousarray(img)),
            torch.from_numpy(flx_norm),
            torch.from_numpy(msk_f32),
            float(self.z[idx]),
        )


# ---------------------------------------------------------------------------
# 2. Image & 1D Spectral Transformer Dual Towers
# ---------------------------------------------------------------------------
class AstroCLIPImageEncoder(nn.Module):
    """MAE-initialized ViT-Small image tower (~22.1M params) exporting embedding + rollout."""

    def __init__(
        self,
        embed_dim: int = 256,
        img_size: int = config.MODEL_IMAGE_SIZE,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        timm.layers.set_fused_attn(False)
        self.backbone = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            img_size=img_size,
            dynamic_img_size=False,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        self._attn_modules = patch_vit_for_explicit_attention(self.backbone)
        self.grid_size = img_size // 16  # 8
        vit_dim = int(self.backbone.num_features)  # 384
        self.proj = nn.Sequential(
            nn.Linear(vit_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def load_mae_weights(self, encoder_state: dict[str, torch.Tensor]) -> None:
        self.backbone.load_state_dict(encoder_state, strict=False)
        self._attn_modules = [blk.attn for blk in self.backbone.blocks]

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(embedding: [B, 256] L2-normalized, vit_attn_rollout: [B, 8, 8])``."""
        tokens = self.backbone.forward_features(image)  # (B, 65, 384)
        cls_tok = tokens[:, 0]
        patch_mean = tokens[:, 1:].mean(dim=1)
        emb = F.normalize(self.proj(torch.cat([cls_tok, patch_mean], dim=-1)), p=2, dim=-1)
        maps = [m.last_attn for m in self._attn_modules if m.last_attn is not None]
        rollout = compute_vit_attention_rollout(maps, grid_size=self.grid_size)
        return emb, rollout


class AstroCLIPSpectrumEncoder(nn.Module):
    """Multi-scale 1D-Conv + 4-layer Spectral Transformer (~4.5M params) on 1,024 log bins."""

    def __init__(
        self,
        embed_dim: int = 256,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_tokens = config.SPEC_NUM_BINS // 8  # 128

        # Multi-scale parallel 1D-Conv stem (k = 5, 11, 21; stride = 2 -> 512)
        self.stem_k5 = nn.Conv1d(2, 32, kernel_size=5, stride=2, padding=2, bias=False)
        self.stem_k11 = nn.Conv1d(2, 32, kernel_size=11, stride=2, padding=5, bias=False)
        self.stem_k21 = nn.Conv1d(2, 32, kernel_size=21, stride=2, padding=10, bias=False)
        self.stem_down = nn.Sequential(
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Conv1d(96, 192, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Conv1d(192, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.mask_pool = nn.AvgPool1d(kernel_size=8, stride=8, padding=0)
        self.register_buffer("pos_embed", self._build_sinusoidal_pos(self.num_tokens, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList(
            [ExplicitTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )

    @staticmethod
    def _build_sinusoidal_pos(n_tokens: int, d_model: int) -> torch.Tensor:
        pos = torch.arange(n_tokens, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(n_tokens, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)  # (1, 128, 256)

    def forward(
        self, flux: torch.Tensor, ivar_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(embedding: [B, 256] L2-normalized, spectral_attn: [B, 128])``."""
        b = flux.size(0)
        x = torch.stack([flux * ivar_mask, ivar_mask], dim=1)  # (B, 2, 1024)
        h = torch.cat([self.stem_k5(x), self.stem_k11(x), self.stem_k21(x)], dim=1)  # (B, 96, 512)
        tokens = self.stem_down(h).transpose(1, 2) + self.pos_embed  # (B, 128, 256)

        val_frac = self.mask_pool(ivar_mask.unsqueeze(1)).squeeze(1)  # (B, 128)
        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tokens], dim=1)  # (B, 129, 256)

        cls_bias = torch.zeros((b, 1), device=seq.device, dtype=seq.dtype)
        tok_bias = torch.where(val_frac < 0.1, torch.full_like(val_frac, -1e4), torch.zeros_like(val_frac))
        key_bias = torch.cat([cls_bias, tok_bias], dim=1).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 129)

        last_attn = None
        for blk in self.blocks:
            seq, last_attn = blk(seq, key_bias)

        cls_out = self.final_norm(seq[:, 0])
        emb = F.normalize(self.proj(cls_out), p=2, dim=-1)

        raw_attn = last_attn.mean(dim=1)[:, 0, 1:]  # (B, 128)
        spectral_attn = raw_attn / raw_attn.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        return emb, spectral_attn


class AstroCLIPModel(nn.Module):
    """Symmetric FP32 InfoNCE dual-encoder aligning galaxy cutouts and 1D optical spectra."""

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.img_encoder = AstroCLIPImageEncoder(embed_dim=embed_dim)
        self.spec_encoder = AstroCLIPSpectrumEncoder(embed_dim=embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def compute_infonce_loss(
        self, z_img: torch.Tensor, z_spec: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Exact symmetric FP32 InfoNCE loss with clamped temperature ``<= ln(100)``."""
        scale = self.logit_scale.float().clamp(max=math.log(100.0)).exp()
        logits = scale * (z_img.float() @ z_spec.float().T)  # (B, B)
        targets = torch.arange(logits.size(0), device=logits.device)
        loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
        return loss, float(scale.item())

    def forward(
        self, image: torch.Tensor, flux: torch.Tensor, ivar_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_img, vit_rollout = self.img_encoder(image)
        z_spec, spec_attn = self.spec_encoder(flux, ivar_mask)
        loss, _ = self.compute_infonce_loss(z_img, z_spec)
        return loss, z_img, z_spec, vit_rollout, spec_attn


# ---------------------------------------------------------------------------
# 3. Frozen-Embedding Redshift Probes (Zero-Shot kNN-15 & Huber MLP)
# ---------------------------------------------------------------------------
def evaluate_redshift_probes(
    z_img_train: np.ndarray,
    y_train: np.ndarray,
    z_img_val: np.ndarray,
    y_val: np.ndarray,
    z_img_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    k: int = 15,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate zero-shot cosine-weighted kNN-15 and frozen-embedding Huber MLP probe."""
    # 1. Zero-shot cosine-weighted kNN-15 on unit hypersphere
    tr_t = torch.from_numpy(z_img_train).float()
    te_t = torch.from_numpy(z_img_test).float()
    y_tr_t = torch.from_numpy(y_train).float()

    knn_preds = []
    chunk = 512
    for start in range(0, te_t.size(0), chunk):
        sim = te_t[start : start + chunk] @ tr_t.T  # (C, N_tr)
        vals, idxs = sim.topk(k=min(k, tr_t.size(0)), dim=1)
        weights = F.softmax(vals * 20.0, dim=1)
        pred = (weights * y_tr_t[idxs]).sum(dim=1)
        knn_preds.append(pred.numpy())
    knn_pred_arr = np.concatenate(knn_preds, axis=0)
    knn_metrics = compute_redshift_metrics(y_test, knn_pred_arr)

    # 2. Lightweight MLP probe (256 -> 128 -> 1, Huber loss delta=0.05) strictly on Train
    config.seed_everything(config.SEED)
    probe = nn.Sequential(
        nn.Linear(z_img_train.shape[1], 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(128, 1),
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.HuberLoss(delta=0.05)

    x_tr_d = torch.from_numpy(z_img_train).float().to(device)
    y_tr_d = torch.from_numpy(y_train).float().to(device)
    x_va_d = torch.from_numpy(z_img_val).float().to(device)
    x_te_d = torch.from_numpy(z_img_test).float().to(device)

    best_val_nmad = float("inf")
    best_state = None
    bs = 512
    for _ in range(40):
        probe.train()
        perm = torch.randperm(x_tr_d.size(0), device=device)
        for s in range(0, x_tr_d.size(0), bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            pred = probe(x_tr_d[idx]).squeeze(-1)
            loss = loss_fn(pred, y_tr_d[idx])
            loss.backward()
            opt.step()
        probe.eval()
        with torch.no_grad():
            va_pred = probe(x_va_d).squeeze(-1).cpu().numpy()
        v_nmad = compute_redshift_metrics(y_val, va_pred)["sigma_nmad"]
        if v_nmad < best_val_nmad:
            best_val_nmad = v_nmad
            best_state = {k_: v_.detach().cpu().clone() for k_, v_ in probe.state_dict().items()}

    if best_state is not None:
        probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        mlp_pred_arr = probe(x_te_d).squeeze(-1).cpu().numpy()
    mlp_metrics = compute_redshift_metrics(y_test, mlp_pred_arr)

    return (
        {
            "redshift_knn_sigma_nmad": knn_metrics["sigma_nmad"],
            "redshift_mlp_sigma_nmad": mlp_metrics["sigma_nmad"],
            "redshift_outlier_rate_pct": mlp_metrics["outlier_rate_pct"],
            "redshift_r2": mlp_metrics["r2"],
            "redshift_mae": mlp_metrics["mae"],
        },
        mlp_pred_arr,
    )


# ---------------------------------------------------------------------------
# 4. Run R6 Training Loop & Embedding Caching
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_astroclip_embeddings(
    model: AstroCLIPModel, loader: DataLoader, device: torch.device
) -> dict[str, np.ndarray]:
    """Run inference over a paired dataset returning embeddings, attention maps, and redshifts."""
    model.eval()
    amp_dtype = resolve_amp_dtype(device)
    z_imgs, z_specs, rollouts, spec_attns, zs = [], [], [], [], []
    for img, flx, msk, z in loader:
        img = img.to(device, non_blocking=True)
        flx = flx.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            zi, ro = model.img_encoder(img)
            zs_b, sa = model.spec_encoder(flx, msk)
        z_imgs.append(zi.float().cpu().numpy())
        z_specs.append(zs_b.float().cpu().numpy())
        rollouts.append(ro.float().cpu().numpy())
        spec_attns.append(sa.float().cpu().numpy())
        zs.append(z.numpy())

    return {
        "emb_img": np.concatenate(z_imgs, axis=0).astype(np.float32),
        "emb_spec": np.concatenate(z_specs, axis=0).astype(np.float32),
        "vit_rollout": np.concatenate(rollouts, axis=0).astype(np.float32),
        "spectral_attn": np.concatenate(spec_attns, axis=0).astype(np.float32),
        "z_true": np.concatenate(zs, axis=0).astype(np.float32),
    }


def train_astroclip(
    work_dir: str | Path | None = None,
    epochs: int = 40,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Train AstroCLIP dual-encoder (Run R6) and export frozen embeddings for R7–R9."""
    config.seed_everything(config.SEED)
    dirs = config.get_work_subdirs(work_dir)
    mmu_dir = dirs["curated"] / "mmu"
    ckpt_dir = dirs["checkpoints"] / "r6_astroclip"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(mmu_dir / "mmu_catalog.parquet")
    rgb = np.load(mmu_dir / "mmu_rgb_uint8.npy")
    sflux = np.load(mmu_dir / "mmu_spec_flux_f16.npy")
    smask = np.load(mmu_dir / "mmu_spec_valid_mask.npy")
    norm = json.loads((mmu_dir / "mmu_norm_stats.json").read_text(encoding="utf-8"))
    ch_mean, ch_std = norm["image_channel_mean"], norm["image_channel_std"]
    spec_mu, spec_sigma = float(norm["spec_mu_f"]), float(norm["spec_sigma_f"])

    z_all = df["z"].to_numpy(dtype=np.float32)
    sp = df["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")

    tr_ds = PairedGalaxySpectrumDataset(rgb, sflux, smask, z_all, tr_idx, ch_mean, ch_std, spec_mu, spec_sigma, train=True)
    tr_eval_ds = PairedGalaxySpectrumDataset(rgb, sflux, smask, z_all, tr_idx, ch_mean, ch_std, spec_mu, spec_sigma, train=False)
    va_ds = PairedGalaxySpectrumDataset(rgb, sflux, smask, z_all, va_idx, ch_mean, ch_std, spec_mu, spec_sigma, train=False)
    te_ds = PairedGalaxySpectrumDataset(rgb, sflux, smask, z_all, te_idx, ch_mean, ch_std, spec_mu, spec_sigma, train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin, drop_last=True)
    tr_eval_loader = DataLoader(tr_eval_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    model = AstroCLIPModel(embed_dim=256).to(device)
    mae_ckpt = dirs["checkpoints"] / "r1_mae_vits" / "best.pt"
    if mae_ckpt.exists():
        mae_enc = torch.load(mae_ckpt, map_location="cpu", weights_only=False)["encoder"]
        model.img_encoder.load_mae_weights(mae_enc)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.img_encoder.parameters(), "lr": 1e-4, "weight_decay": 0.05},
            {"params": model.spec_encoder.parameters(), "lr": 5e-4, "weight_decay": 0.05},
            {"params": [model.logit_scale], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )

    warmup = min(4, max(1, epochs // 10))
    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_epoch = 0
    best_val_r10 = -1.0
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        st = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"]) + 1
        best_val_r10 = float(st.get("best_val_r10", -1.0))

    for epoch in range(start_epoch, epochs):
        model.train()
        for img, flx, msk, _ in tr_loader:
            img = img.to(device, non_blocking=True)
            flx = flx.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, _, _, _, _ = model(img, flx, msk)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        scheduler.step()

        va_out = extract_astroclip_embeddings(model, va_loader, device)
        val_ret = compute_retrieval_metrics(va_out["emb_img"], va_out["emb_spec"])
        val_r10 = 0.5 * (val_ret["i2s_recall_at_10"] + val_ret["s2i_recall_at_10"])

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_r10": max(best_val_r10, val_r10),
        }
        save_atomic_checkpoint(state, last_ckpt)
        if val_r10 > best_val_r10:
            best_val_r10 = val_r10
            save_atomic_checkpoint(state, best_ckpt)

    # Load best checkpoint and cache frozen embeddings across all 3 splits
    best_st = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_st["model"])

    tr_out = extract_astroclip_embeddings(model, tr_eval_loader, device)
    va_out = extract_astroclip_embeddings(model, va_loader, device)
    te_out = extract_astroclip_embeddings(model, te_loader, device)

    np.savez(ckpt_dir / "embeddings_train.npz", indices=tr_idx, emb_img=tr_out["emb_img"], emb_spec=tr_out["emb_spec"], z_true=tr_out["z_true"])
    np.savez(ckpt_dir / "embeddings_val.npz", indices=va_idx, emb_img=va_out["emb_img"], emb_spec=va_out["emb_spec"], z_true=va_out["z_true"])
    np.savez(
        ckpt_dir / "embeddings_test.npz",
        indices=te_idx,
        emb_img=te_out["emb_img"],
        emb_spec=te_out["emb_spec"],
        vit_rollout=te_out["vit_rollout"],
        spectral_attn=te_out["spectral_attn"],
        z_true=te_out["z_true"],
    )

    ret_metrics = compute_retrieval_metrics(te_out["emb_img"], te_out["emb_spec"])
    z_metrics, mlp_pred_test = evaluate_redshift_probes(
        tr_out["emb_img"], tr_out["z_true"],
        va_out["emb_img"], va_out["z_true"],
        te_out["emb_img"], te_out["z_true"],
        device=device,
    )

    # Deterministic 500-point redshift scatter sample for /app/research
    rng = np.random.default_rng(config.SEED)
    n_sc = min(500, te_out["z_true"].size)
    sc_idx = np.sort(rng.choice(te_out["z_true"].size, size=n_sc, replace=False))
    scatter_sample = [
        {"z_true": round(float(te_out["z_true"][i]), 5), "z_pred": round(float(mlp_pred_test[i]), 5)}
        for i in sc_idx
    ]

    metrics = {
        **ret_metrics,
        **z_metrics,
        "redshift_scatter_sample": scatter_sample,
        "params_img_m": round(sum(p.numel() for p in model.img_encoder.parameters()) / 1e6, 2),
        "params_spec_m": round(sum(p.numel() for p in model.spec_encoder.parameters()) / 1e6, 2),
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, "checkpoints/r6_astroclip")
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 4: Train AstroCLIP multimodal dual-encoder.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(json.dumps(train_astroclip(work_dir=args.work_dir, epochs=args.epochs, batch_size=args.batch_size), indent=2))


if __name__ == "__main__":
    main()
