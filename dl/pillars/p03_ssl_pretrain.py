"""Pillar 3 — Astrophysical Masked Autoencoder SSL & 4-Point Label-Efficiency Suite (Runs R1 & R3).

Implements:
1. ``AstroMAE`` (Run R1, ~23.8M params): Asymmetric Masked Autoencoder over a ``timm``
   ``vit_small_patch16_224(img_size=128)`` encoder (64 patches of 16x16; masks exactly
   48/64 = 75% patches; 4-layer 192-D decoder). Minimizes unnormalized MSE directly in
   ``[0, 1]`` Lupton-RGB space (``norm_pix_loss=False``) with D4 symmetry only so galaxy
   color physics and dark sky backgrounds remain intact.
2. ``run_label_efficiency_benchmark`` (Run R3): Evaluates **Scratch ViT-Small**,
   **MAE Frozen Linear Probe**, and **MAE Full Fine-Tune (LLRD=0.75)** across stratified
   Galaxy10 Train subsets of **1%, 10%, 25%, and 100%** labels on locked Galaxy10 Test,
   plus frozen cosine ``kNN-20`` retrieval accuracy.

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p03_ssl_pretrain --work-dir /content/cosmosight_work --stage all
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
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from dl import config
from dl.data.transforms import apply_d4_transform
from dl.eval.astro_metrics import compute_classification_metrics
from dl.pillars.p01_vision_backbones import (
    GalaxyMorphologyDataset,
    SoftTargetFocalLoss,
    ViTMorphologyNet,
    apply_mixup,
    load_shared_image_norm_stats,
    maybe_sync_checkpoints_to_hf,
    patch_vit_for_explicit_attention,
    predict_with_d4_tta,
    resolve_amp_dtype,
    save_atomic_checkpoint,
)


# ---------------------------------------------------------------------------
# 1. Unlabeled DESI Cutout Dataset (Exact D4 Symmetry Only — Zero Color Jitter)
# ---------------------------------------------------------------------------
class UnlabeledGalaxyMAEDataset(Dataset):
    """Returns ``(standardized_chw, target_rgb_01_chw)`` with identical D4 orientation."""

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
        img = np.transpose(self.rgb[idx].astype(np.float32) / 255.0, (2, 0, 1))
        if self.train:
            img = apply_d4_transform(img, int(np.random.randint(0, 8)), channels_first=True)
        norm_img = (img - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(norm_img)), torch.from_numpy(np.ascontiguousarray(img))


# ---------------------------------------------------------------------------
# 2. AstroMAE Architecture (75% Masking, norm_pix_loss=False, Transferable ViT-Small)
# ---------------------------------------------------------------------------
class AstroMAE(nn.Module):
    """Masked Autoencoder pretraining a transferable ``vit_small_patch16_224(img_size=128)``."""

    def __init__(
        self,
        img_size: int = config.MODEL_IMAGE_SIZE,
        patch_size: int = 16,
        mask_ratio: float = 0.75,
        decoder_embed_dim: int = 192,
        decoder_depth: int = 4,
        decoder_num_heads: int = 3,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size  # 8
        self.num_patches = self.grid_size * self.grid_size  # 64
        self.mask_ratio = mask_ratio
        self.num_keep = int(round(self.num_patches * (1.0 - mask_ratio)))  # 16

        timm.layers.set_fused_attn(False)
        self.encoder = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            img_size=img_size,
            dynamic_img_size=False,
            num_classes=0,
        )
        patch_vit_for_explicit_attention(self.encoder)
        enc_dim = int(self.encoder.num_features)  # 384

        # Lightweight 4-layer MAE decoder
        self.decoder_embed = nn.Linear(enc_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, decoder_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=decoder_embed_dim,
            nhead=decoder_num_heads,
            dim_feedforward=decoder_embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder_blocks = nn.TransformerEncoder(dec_layer, num_layers=decoder_depth)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * 3)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, 3, H, W)`` -> ``(B, num_patches, patch_size^2 * 3)``."""
        p = self.patch_size
        b, c, h, w = imgs.shape
        gh, gw = h // p, w // p
        x = imgs.reshape(b, c, gh, p, gw, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(b, gh * gw, p * p * c)
        return x

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, num_patches, patch_size^2 * 3)`` -> ``(B, 3, H, W)``."""
        p = self.patch_size
        b = patches.shape[0]
        g = self.grid_size
        x = patches.reshape(b, g, g, p, p, 3)
        return x.permute(0, 5, 1, 3, 2, 4).reshape(b, 3, g * p, g * p)

    def random_masking(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Randomly mask ``mask_ratio`` patches per sample (exact 48/64 masked)."""
        b, l, d = x.shape
        len_keep = self.num_keep
        noise = torch.rand(b, l, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

        mask = torch.ones((b, l), device=x.device, dtype=torch.float32)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)  # 1 = masked, 0 = visible
        return x_masked, mask, ids_restore

    def forward_encoder(
        self, x_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.encoder.patch_embed(x_norm)  # (B, 64, 384)
        pos_embed = self.encoder.pos_embed
        # Add patch positional embeddings (skip CLS pos embed at index 0)
        x = x + pos_embed[:, 1:, :]
        x, mask, ids_restore = self.random_masking(x)

        cls_token = (self.encoder.cls_token + pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # (B, 17, 384)
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)
        return x, mask, ids_restore

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.decoder_embed(x)  # (B, 17, 192)
        b, _, d = x.shape
        n_mask = ids_restore.shape[1] - (x.shape[1] - 1)
        mask_tokens = self.mask_token.expand(b, n_mask, d)
        x_no_cls = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_unshuffled = torch.gather(x_no_cls, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, d))
        x = torch.cat([x[:, :1, :], x_unshuffled], dim=1) + self.decoder_pos_embed
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)
        return self.decoder_pred(x[:, 1:, :])  # (B, 64, 768)

    def forward(
        self, x_norm: torch.Tensor, target_rgb_01: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute unnormalized Lupton-RGB masked reconstruction MSE (``norm_pix_loss=False``)."""
        latent, mask, ids_restore = self.forward_encoder(x_norm)
        pred_patches = self.forward_decoder(latent, ids_restore)
        target_patches = self.patchify(target_rgb_01)

        loss_per_patch = (pred_patches - target_patches).pow(2).mean(dim=-1)  # (B, 64)
        loss = (loss_per_patch * mask).sum() / mask.sum().clamp(min=1.0)
        return loss, pred_patches, mask

    def export_encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Return ``timm``-compatible ViT-Small encoder weights for Pillars 1, 3, and 4."""
        return {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()}


# ---------------------------------------------------------------------------
# 3. Run R1: MAE Pretraining on Unlabeled DESI Train Cutouts
# ---------------------------------------------------------------------------
def pretrain_mae(
    work_dir: str | Path | None = None,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
) -> dict[str, Any]:
    """Pretrain AstroMAE on unlabeled DESI Legacy Survey Train cutouts (Run R1)."""
    config.seed_everything(config.SEED)
    dirs = config.get_work_subdirs(work_dir)
    mmu_dir = dirs["curated"] / "mmu"
    ckpt_dir = dirs["checkpoints"] / "r1_mae_vits"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(mmu_dir / "mmu_catalog.parquet")
    rgb = np.load(mmu_dir / "mmu_rgb_uint8.npy")  # Staged locally (~2.5-3.5 GB fits in Colab High-RAM)
    tr_idx = np.flatnonzero((df["split"] == "train").to_numpy())
    va_idx = np.flatnonzero((df["split"] == "val").to_numpy())
    ch_mean, ch_std, _ = load_shared_image_norm_stats(work_dir)

    train_ds = UnlabeledGalaxyMAEDataset(rgb, tr_idx, ch_mean, ch_std, train=True)
    val_ds = UnlabeledGalaxyMAEDataset(rgb, va_idx, ch_mean, ch_std, train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    model = AstroMAE(mask_ratio=0.75).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

    warmup = min(10, max(1, epochs // 10))
    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_epoch = 0
    best_val_loss = float("inf")
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        st = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"]) + 1
        best_val_loss = float(st.get("best_val_loss", float("inf")))

    for epoch in range(start_epoch, epochs):
        model.train()
        for x_norm, x_01 in train_loader:
            x_norm = x_norm.to(device, non_blocking=True)
            x_01 = x_01.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, _, _ = model(x_norm, x_01)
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

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_norm, x_01 in val_loader:
                x_norm = x_norm.to(device, non_blocking=True)
                x_01 = x_01.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    vloss, _, _ = model(x_norm, x_01)
                val_losses.append(float(vloss.item()))
        val_mse = float(np.mean(val_losses)) if val_losses else float("inf")

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "encoder": model.export_encoder_state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": min(best_val_loss, val_mse),
        }
        save_atomic_checkpoint(state, last_ckpt)
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            save_atomic_checkpoint(state, best_ckpt)

    summary = {
        "model": "AstroMAE ViT-Small",
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "train_unlabeled_count": int(tr_idx.size),
        "best_val_masked_mse": best_val_loss,
        "best_checkpoint": str(best_ckpt),
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, "checkpoints/r1_mae_vits")
    return summary


# ---------------------------------------------------------------------------
# 4. Run R3: 4-Point Label-Efficiency Benchmark (1%, 10%, 25%, 100%) & kNN-20
# ---------------------------------------------------------------------------
def _build_llrd_param_groups(model: ViTMorphologyNet, base_lr: float, decay: float = 0.75, weight_decay: float = 0.05) -> list[dict[str, Any]]:
    """Assign Layer-Wise Learning Rate Decay (LLRD=0.75) across 12 ViT blocks + head."""
    num_layers = len(model.backbone.blocks) + 1
    groups: dict[tuple[int, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if param.ndim <= 1 or name.endswith(".bias") else weight_decay
        if name.startswith("head"):
            layer_id = num_layers
        elif "patch_embed" in name or "cls_token" in name or "pos_embed" in name:
            layer_id = 0
        elif "blocks." in name:
            blk_idx = int(name.split("blocks.")[1].split(".")[0])
            layer_id = blk_idx + 1
        else:
            layer_id = num_layers
        groups.setdefault((layer_id, wd), []).append(param)

    param_groups = []
    for (layer_id, wd), params in groups.items():
        scale = decay ** (num_layers - layer_id)
        param_groups.append({"params": params, "lr": base_lr * scale, "weight_decay": wd})
    return param_groups


def _sample_stratified_subset(indices: np.ndarray, labels: np.ndarray, frac: float, seed: int = config.SEED) -> np.ndarray:
    """Return a deterministic stratified subset covering every class."""
    if frac >= 0.999:
        return indices
    n_take = max(int(round(indices.size * frac)), len(config.GZ10_CLASS_NAMES) * 2)
    n_take = min(n_take, indices.size)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_take, random_state=seed)
    sub_pos, _ = next(sss.split(np.zeros((indices.size, 1)), labels[indices]))
    return indices[sub_pos]


@torch.no_grad()
def _compute_knn20_accuracy(
    encoder_state: dict[str, torch.Tensor],
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    k: int = 20,
) -> float:
    """Evaluate cosine kNN-20 accuracy in frozen MAE ``[CLS]`` latent space."""
    model = ViTMorphologyNet(pretrained=False).to(device)
    model.load_mae_encoder_weights(encoder_state)
    model.eval()
    amp_dtype = resolve_amp_dtype(device)

    def _embed(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
        embs, ys = [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                feat = model.backbone(x).float()
            embs.append(F.normalize(feat, dim=-1).cpu())
            ys.append(y.long().cpu())
        return torch.cat(embs, dim=0), torch.cat(ys, dim=0)

    z_tr, y_tr = _embed(train_loader)
    z_te, y_te = _embed(test_loader)
    sim = z_te @ z_tr.T  # (N_te, N_tr)
    topk_idx = sim.topk(k=min(k, z_tr.size(0)), dim=1).indices
    topk_y = y_tr[topk_idx]  # (N_te, k)
    preds = torch.mode(topk_y, dim=1).values
    return float((preds == y_te).float().mean().item())


def _train_vit_variant(
    mode: str,
    rgb: np.ndarray,
    labels: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    ch_mean: list[float],
    ch_std: list[float],
    mae_encoder_state: dict[str, torch.Tensor] | None,
    device: torch.device,
    epochs: int,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Train one ViT-Small regime: ``scratch``, ``mae_linear``, or ``mae_finetune``."""
    config.seed_everything(config.SEED)
    bs = 32 if tr_idx.size < 400 else 128
    pin = device.type == "cuda"

    tr_ds = GalaxyMorphologyDataset(rgb, labels, tr_idx, ch_mean, ch_std, train=True)
    va_ds = GalaxyMorphologyDataset(rgb, labels, va_idx, ch_mean, ch_std, train=False)
    te_ds = GalaxyMorphologyDataset(rgb, labels, te_idx, ch_mean, ch_std, train=False)

    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=pin, drop_last=(tr_idx.size >= bs))
    va_loader = DataLoader(va_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=pin)

    model = ViTMorphologyNet(pretrained=False).to(device)
    if mode in ("mae_linear", "mae_finetune"):
        if mae_encoder_state is None:
            raise RuntimeError("MAE encoder state dict required for mae_linear / mae_finetune")
        model.load_mae_encoder_weights(mae_encoder_state)

    if mode == "mae_linear":
        for p in model.backbone.parameters():
            p.requires_grad = False
        optimizer: torch.optim.Optimizer = torch.optim.SGD(model.head.parameters(), lr=1e-2, momentum=0.9)
    elif mode == "mae_finetune":
        optimizer = torch.optim.AdamW(_build_llrd_param_groups(model, base_lr=1e-4, decay=0.75, weight_decay=0.05))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)

    counts = np.maximum(np.bincount(labels[tr_idx], minlength=len(config.GZ10_CLASS_NAMES)), 1).astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(counts)
    cls_weights = torch.from_numpy(inv_sqrt / inv_sqrt.mean()).to(device)
    criterion = SoftTargetFocalLoss(
        num_classes=len(config.GZ10_CLASS_NAMES), gamma=2.0, label_smoothing=0.05, class_weights=cls_weights
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp_dtype = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_val_f1 = -1.0
    best_weights = None
    for _ in range(epochs):
        model.train()
        if mode == "mae_linear":
            model.backbone.eval()
        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_in, y_in = (x, y) if mode == "mae_linear" else apply_mixup(x, y, num_classes=len(config.GZ10_CLASS_NAMES))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x_in)
                loss = criterion(logits, y_in)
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

        val_probs, val_y, _ = predict_with_d4_tta(model, va_loader, device, use_tta=False)
        vf1 = compute_classification_metrics(val_y, val_probs)["macro_f1"]
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict(best_weights)
        if save_path is not None:
            save_atomic_checkpoint({"model": best_weights, "mode": mode, "best_val_f1": best_val_f1}, save_path)

    test_probs, test_y, thr_1x = predict_with_d4_tta(model, te_loader, device, use_tta=(tr_idx.size > 5000))
    m = compute_classification_metrics(test_y, test_probs)
    m["throughput_img_s"] = round(thr_1x, 1)
    m["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    return m


def run_label_efficiency_benchmark(
    work_dir: str | Path | None = None,
    fractions_pct: tuple[int, ...] = (1, 10, 25, 100),
) -> dict[str, Any]:
    """Run R3: 4-point SSL label-efficiency curve (1%, 10%, 25%, 100%) + kNN-20 + ViT leaderboard."""
    dirs = config.get_work_subdirs(work_dir)
    gz_dir = dirs["curated"] / "gz10"
    mae_ckpt = dirs["checkpoints"] / "r1_mae_vits" / "best.pt"
    out_dir = dirs["checkpoints"] / "r3_vits_ssl_suite"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(gz_dir / "gz10_catalog.parquet")
    rgb = np.load(gz_dir / "gz10_rgb_uint8.npy")
    labels = df["label"].to_numpy(dtype=np.int64)
    sp = df["split"].to_numpy(dtype=str)
    tr_full = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")
    ch_mean, ch_std, _ = load_shared_image_norm_stats(work_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mae_state = torch.load(mae_ckpt, map_location="cpu", weights_only=False)["encoder"]

    # Frozen kNN-20 on full GZ10 Train -> Test
    tr_eval_loader = DataLoader(GalaxyMorphologyDataset(rgb, labels, tr_full, ch_mean, ch_std, train=False), batch_size=128, num_workers=2)
    te_eval_loader = DataLoader(GalaxyMorphologyDataset(rgb, labels, te_idx, ch_mean, ch_std, train=False), batch_size=128, num_workers=2)
    knn20_acc = _compute_knn20_accuracy(mae_state, tr_eval_loader, te_eval_loader, device=device, k=20)

    scratch_f1s, linear_f1s, ft_f1s = [], [], []
    full_metrics: dict[str, dict[str, Any]] = {}

    for pct in fractions_pct:
        sub_tr = _sample_stratified_subset(tr_full, labels, frac=pct / 100.0, seed=config.SEED)
        ep_ft = 45 if pct < 100 else 35
        ep_lin = 50 if pct < 100 else 35

        m_scr = _train_vit_variant(
            "scratch", rgb, labels, sub_tr, va_idx, te_idx, ch_mean, ch_std, None, device, epochs=ep_ft,
            save_path=(out_dir / "vit_scratch_100pct.pt") if pct == 100 else None,
        )
        m_lin = _train_vit_variant(
            "mae_linear", rgb, labels, sub_tr, va_idx, te_idx, ch_mean, ch_std, mae_state, device, epochs=ep_lin
        )
        m_ft = _train_vit_variant(
            "mae_finetune", rgb, labels, sub_tr, va_idx, te_idx, ch_mean, ch_std, mae_state, device, epochs=ep_ft,
            save_path=(out_dir / "vit_mae_ft_100pct.pt") if pct == 100 else None,
        )

        scratch_f1s.append(m_scr["macro_f1"])
        linear_f1s.append(m_lin["macro_f1"])
        ft_f1s.append(m_ft["macro_f1"])
        if pct == 100:
            full_metrics["vit_scratch"] = {**m_scr, "model": "ViT-Small (Scratch)", "paradigm": "vit", "is_serving": False}
            full_metrics["vit_mae_ft"] = {**m_ft, "model": "ViT-Small (MAE Pretrained)", "paradigm": "ssl_vit", "is_serving": False}

    result = {
        "ssl_label_efficiency": {
            "fractions_pct": list(fractions_pct),
            "scratch_vit_macro_f1": scratch_f1s,
            "mae_linear_macro_f1": linear_f1s,
            "mae_finetune_macro_f1": ft_f1s,
            "mae_knn20_acc": knn20_acc,
        },
        "vision_vit_entries": full_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(out_dir, "checkpoints/r3_vits_ssl_suite")
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 3: AstroMAE SSL pretraining & label-efficiency suite.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--stage", choices=["all", "pretrain", "benchmark"], default="all")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out: dict[str, Any] = {}
    if args.stage in ("all", "pretrain"):
        out["mae_pretrain"] = pretrain_mae(work_dir=args.work_dir, epochs=args.epochs, batch_size=args.batch_size)
    if args.stage in ("all", "benchmark"):
        out["label_efficiency"] = run_label_efficiency_benchmark(work_dir=args.work_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
