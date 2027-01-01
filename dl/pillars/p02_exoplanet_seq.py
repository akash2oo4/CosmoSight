"""Pillar 2 — 1D Exoplanet Transit Sequence Deep Learning (Runs R4 & R5).

Implements both serving architectures over the unified 4-input ONNX contract
``(global_view[B, 2001], global_valid_mask[B, 2001], local_view[B, 201], local_valid_mask[B, 201])``:
1. ``DualViewResNet1D`` (Run R4, ~1.86M params): AstroNet-style dual-branch 1D Squeeze-and-Excitation
   ResNet with a 3-head epistemic classifier emitting ``(logits[B, 3], ensemble_logits[B, 3, 3])``.
2. ``TransitPatchTST`` (Run R5, ~1.42M params): Continuous-time Fourier-encoded PatchTST Transformer
   (80 global patches + 40 local patches + [CLS] = 121 tokens) with ONNX-safe finite ``-1e4``
   cadence-gap masking, 3-head epistemic classifier, and native forward temporal attention outputs
   ``(logits[B, 3], ensemble_logits[B, 3, 3], temporal_attn[B, 80], local_attn[B, 40])``.

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p02_exoplanet_seq --work-dir /content/cosmosight_work --model both
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dl import config
from dl.eval.astro_metrics import compute_transit_metrics
from dl.pillars.p01_vision_backbones import (
    SoftTargetFocalLoss,
    maybe_sync_checkpoints_to_hf,
    resolve_amp_dtype,
    save_atomic_checkpoint,
)


# ---------------------------------------------------------------------------
# Dataset with Domain-Authentic Light-Curve Augmentations
# ---------------------------------------------------------------------------
class ExoplanetLightCurveDataset(Dataset):
    """Dual-view (2001 global, 201 local) NASA TESS light-curve dataset."""

    def __init__(
        self,
        global_views: np.ndarray,
        global_masks: np.ndarray,
        local_views: np.ndarray,
        local_masks: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        train: bool = False,
    ) -> None:
        self.gv = global_views
        self.gm = global_masks
        self.lv = local_views
        self.lm = local_masks
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.train = train

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(
        self, i: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        idx = int(self.indices[i])
        gv = self.gv[idx].astype(np.float32).copy()
        gm = (self.gm[idx] > 0.5).astype(np.float32).copy()
        lv = self.lv[idx].astype(np.float32).copy()
        lm = (self.lm[idx] > 0.5).astype(np.float32).copy()

        if self.train:
            # 1. Exact time reversal symmetry (transits are symmetric around t0)
            if np.random.rand() < 0.5:
                gv = gv[::-1].copy()
                gm = gm[::-1].copy()
                lv = lv[::-1].copy()
                lm = lm[::-1].copy()

            # 2. Small local transit center jitter (+/- 3 bins)
            shift = int(np.random.randint(-3, 4))
            if shift != 0:
                lv = np.roll(lv, shift)
                lm = np.roll(lm, shift)

            # 3. Random contiguous cadence-gap dropout (5%-15% of orbit)
            if np.random.rand() < 0.5:
                gap_len = int(np.random.randint(int(0.05 * gv.size), int(0.15 * gv.size) + 1))
                start = int(np.random.randint(0, max(1, gv.size - gap_len)))
                gv[start : start + gap_len] = 0.0
                gm[start : start + gap_len] = 0.0

            # 4. Photometric Gaussian jitter strictly on valid bins
            gv = np.clip(gv + np.random.normal(0.0, 0.05, size=gv.shape).astype(np.float32) * gm, -20.0, 10.0)
            lv = np.clip(lv + np.random.normal(0.0, 0.05, size=lv.shape).astype(np.float32) * lm, -20.0, 10.0)

        return (
            torch.from_numpy(gv),
            torch.from_numpy(gm),
            torch.from_numpy(lv),
            torch.from_numpy(lm),
            int(self.labels[idx]),
        )


# ---------------------------------------------------------------------------
# 1. Dual-View 1D SE-ResNet (Run R4, ~1.86M params)
# ---------------------------------------------------------------------------
class SEResBlock1D(nn.Module):
    """1D Residual block with Squeeze-and-Excitation channel recalibration."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2, reduction: int = 8) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        mid = max(8, out_ch // reduction)
        self.se = nn.Sequential(
            nn.Linear(out_ch, mid),
            nn.SiLU(),
            nn.Linear(mid, out_ch),
            nn.Sigmoid(),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        w = self.se(h.mean(dim=-1)).unsqueeze(-1)
        h = h * w
        return F.silu(h + self.shortcut(x))


class DualViewResNet1D(nn.Module):
    """Dual-branch 1D SE-ResNet with 3-head epistemic classifier over unified 4-input contract."""

    def __init__(self, num_classes: int = len(config.LC_CLASS_NAMES), n_heads: int = 3) -> None:
        super().__init__()
        self.global_stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.global_blocks = nn.Sequential(
            SEResBlock1D(32, 64, kernel_size=5, stride=2),
            SEResBlock1D(64, 128, kernel_size=5, stride=2),
            SEResBlock1D(128, 256, kernel_size=5, stride=2),
            SEResBlock1D(256, 256, kernel_size=5, stride=2),
        )
        self.local_stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.local_blocks = nn.Sequential(
            SEResBlock1D(32, 64, kernel_size=5, stride=2),
            SEResBlock1D(64, 128, kernel_size=5, stride=2),
            SEResBlock1D(128, 128, kernel_size=5, stride=2),
        )
        self.fusion = nn.Sequential(
            nn.Linear(512 + 256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        heads = []
        for idx in range(n_heads):
            gen = torch.Generator().manual_seed(config.ENSEMBLE_SEEDS[idx % len(config.ENSEMBLE_SEEDS)])
            lin = nn.Linear(256, num_classes)
            nn.init.trunc_normal_(lin.weight, std=0.02, generator=gen)
            nn.init.zeros_(lin.bias)
            heads.append(nn.Sequential(nn.Dropout(0.15), lin))
        self.heads = nn.ModuleList(heads)

    def forward(
        self,
        global_view: torch.Tensor,
        global_valid_mask: torch.Tensor,
        local_view: torch.Tensor,
        local_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xg = torch.stack([global_view * global_valid_mask, global_valid_mask], dim=1)  # (B, 2, 2001)
        xl = torch.stack([local_view * local_valid_mask, local_valid_mask], dim=1)     # (B, 2, 201)

        hg = self.global_blocks(self.global_stem(xg))  # (B, 256, L_g)
        hl = self.local_blocks(self.local_stem(xl))    # (B, 128, L_l)

        fg = torch.cat([hg.mean(dim=-1), hg.amax(dim=-1)], dim=-1)  # (B, 512)
        fl = torch.cat([hl.mean(dim=-1), hl.amax(dim=-1)], dim=-1)  # (B, 256)
        fused = self.fusion(torch.cat([fg, fl], dim=-1))            # (B, 256)

        ensemble_logits = torch.stack([head(fused) for head in self.heads], dim=1)  # (B, 3, 3)
        logits = ensemble_logits.mean(dim=1)                                        # (B, 3)
        return logits, ensemble_logits


# ---------------------------------------------------------------------------
# 2. Continuous-Time PatchTST Transformer with Cadence Masking (Run R5, ~1.42M)
# ---------------------------------------------------------------------------
class ExplicitTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention block with ONNX-safe finite additive key bias."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, d_ff: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, key_attn_bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Args: ``key_attn_bias`` shape ``(B, 1, 1, L)`` containing ``0.0`` or ``-1e4``."""
        b, l, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, l, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = (q @ k.transpose(-2, -1)) * self.scale + key_attn_bias
        attn = F.softmax(scores, dim=-1)
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(b, l, c)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x, attn


class TransitPatchTST(nn.Module):
    """Dual-view continuous-time PatchTST Transformer exporting native temporal attention.

    Exact zero-padding patching:
    - Global ``2001`` bins with ``kernel=26, stride=25`` -> exactly ``80`` tokens.
    - Local  ``201`` bins  with ``kernel=6,  stride=5``  -> exactly ``40`` tokens.
    - Sequence: ``[CLS] + 80 global + 40 local = 121`` tokens.
    """

    def __init__(
        self,
        num_classes: int = len(config.LC_CLASS_NAMES),
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.15,
        n_heads_ens: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_global_tokens = 80
        self.n_local_tokens = 40

        self.global_patch = nn.Conv1d(2, d_model, kernel_size=26, stride=25, padding=0)
        self.local_patch = nn.Conv1d(2, d_model, kernel_size=6, stride=5, padding=0)
        self.global_mask_pool = nn.AvgPool1d(kernel_size=26, stride=25, padding=0)
        self.local_mask_pool = nn.AvgPool1d(kernel_size=6, stride=5, padding=0)

        # Multi-frequency Fourier continuous-time phase encoding (omega_k = 2^k * pi, k=0..15)
        g_phase = torch.linspace(-0.5, 0.5, self.n_global_tokens)
        l_phase = torch.linspace(-0.15, 0.15, self.n_local_tokens)
        self.register_buffer("global_fourier", self._make_fourier(g_phase))  # (1, 80, 32)
        self.register_buffer("local_fourier", self._make_fourier(l_phase))   # (1, 40, 32)

        self.time_proj = nn.Linear(32, d_model)
        self.valid_proj = nn.Linear(1, d_model)
        self.view_embed = nn.Embedding(2, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList(
            [ExplicitTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        heads = []
        for idx in range(n_heads_ens):
            gen = torch.Generator().manual_seed(config.ENSEMBLE_SEEDS[idx % len(config.ENSEMBLE_SEEDS)])
            lin = nn.Linear(d_model, num_classes)
            nn.init.trunc_normal_(lin.weight, std=0.02, generator=gen)
            nn.init.zeros_(lin.bias)
            heads.append(nn.Sequential(nn.Dropout(dropout), lin))
        self.heads = nn.ModuleList(heads)

    @staticmethod
    def _make_fourier(phases: torch.Tensor, n_freqs: int = 16) -> torch.Tensor:
        freqs = (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi
        angles = phases[:, None] * freqs[None, :]  # (L, 16)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).unsqueeze(0)  # (1, L, 32)

    def forward(
        self,
        global_view: torch.Tensor,
        global_valid_mask: torch.Tensor,
        local_view: torch.Tensor,
        local_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = global_view.size(0)
        xg = torch.stack([global_view * global_valid_mask, global_valid_mask], dim=1)  # (B, 2, 2001)
        xl = torch.stack([local_view * local_valid_mask, local_valid_mask], dim=1)     # (B, 2, 201)

        tok_g = self.global_patch(xg).transpose(1, 2)  # (B, 80, D)
        tok_l = self.local_patch(xl).transpose(1, 2)   # (B, 40, D)

        val_g = self.global_mask_pool(global_valid_mask.unsqueeze(1)).transpose(1, 2)  # (B, 80, 1)
        val_l = self.local_mask_pool(local_valid_mask.unsqueeze(1)).transpose(1, 2)    # (B, 40, 1)

        view_g = self.view_embed.weight[0].view(1, 1, self.d_model)
        view_l = self.view_embed.weight[1].view(1, 1, self.d_model)

        tok_g = tok_g + self.time_proj(self.global_fourier) + self.valid_proj(val_g) + view_g
        tok_l = tok_l + self.time_proj(self.local_fourier) + self.valid_proj(val_l) + view_l

        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tok_g, tok_l], dim=1)  # (B, 121, D)

        # Finite ONNX-safe key mask bias: -1e4 where patch valid fraction < 0.05 (CLS always valid)
        cls_bias = torch.zeros((b, 1), device=seq.device, dtype=seq.dtype)
        g_bias = torch.where(val_g.squeeze(-1) < 0.05, torch.full_like(val_g.squeeze(-1), -1e4), torch.zeros_like(val_g.squeeze(-1)))
        l_bias = torch.where(val_l.squeeze(-1) < 0.05, torch.full_like(val_l.squeeze(-1), -1e4), torch.zeros_like(val_l.squeeze(-1)))
        key_bias = torch.cat([cls_bias, g_bias, l_bias], dim=1).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 121)

        last_attn = None
        for blk in self.blocks:
            seq, last_attn = blk(seq, key_bias)

        cls_out = self.final_norm(seq[:, 0])
        ensemble_logits = torch.stack([head(cls_out) for head in self.heads], dim=1)  # (B, 3, 3)
        logits = ensemble_logits.mean(dim=1)                                          # (B, 3)

        # Native forward [CLS] attention over 80 global and 40 local patches normalized to [0, 1]
        cls_attn = last_attn.mean(dim=1)[:, 0, 1:]  # (B, 120)
        g_raw = cls_attn[:, : self.n_global_tokens]
        l_raw = cls_attn[:, self.n_global_tokens :]
        temporal_attn = g_raw / g_raw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        local_attn = l_raw / l_raw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        return logits, ensemble_logits, temporal_attn, local_attn


# ---------------------------------------------------------------------------
# 3. Training Loop (Runs R4 & R5)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_transit_model(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return ``(probs, epistemic_std, y_true, latency_ms_per_sample)``."""
    model.eval()
    amp_dtype = resolve_amp_dtype(device)
    probs_all, std_all, y_all = [], [], []
    n_samples = 0
    t0 = time.perf_counter()

    for gv, gm, lv, lm, y in loader:
        gv = gv.to(device, non_blocking=True)
        gm = gm.to(device, non_blocking=True)
        lv = lv.to(device, non_blocking=True)
        lm = lm.to(device, non_blocking=True)
        n_samples += gv.size(0)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(gv, gm, lv, lm)
            logits, ens_logits = out[0], out[1]
        p = F.softmax(logits.float(), dim=-1)
        p_ens = F.softmax(ens_logits.float(), dim=-1)  # (B, 3, 3)
        ep_std = p_ens.std(dim=1).mean(dim=-1)
        probs_all.append(p.cpu().numpy())
        std_all.append(ep_std.cpu().numpy())
        y_all.append(y.numpy())

    ms_per = 1000.0 * (time.perf_counter() - t0) / max(n_samples, 1)
    return np.concatenate(probs_all, axis=0), np.concatenate(std_all, axis=0), np.concatenate(y_all, axis=0), ms_per


def train_exoplanet_model(
    model_type: str = "patchtst",
    work_dir: str | Path | None = None,
    epochs: int | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Train Run R4 (``resnet1d``) or Run R5 (``patchtst``) on bulk TESS Star-ID splits."""
    config.seed_everything(config.SEED)
    dirs = config.get_work_subdirs(work_dir)
    tess_dir = dirs["curated"] / "tess"

    is_patchtst = model_type == "patchtst"
    ckpt_name = "r5_patchtst" if is_patchtst else "r4_resnet1d_dual"
    ckpt_dir = dirs["checkpoints"] / ckpt_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_epochs = epochs if epochs is not None else (50 if is_patchtst else 45)
    lr = 5e-4 if is_patchtst else 1e-3
    wd = 2e-2 if is_patchtst else 1e-2

    df = pd.read_parquet(tess_dir / "tess_catalog.parquet")
    gv = np.load(tess_dir / "tess_global_views_f32.npy")
    gm = np.load(tess_dir / "tess_global_masks_u8.npy")
    lv = np.load(tess_dir / "tess_local_views_f32.npy")
    lm = np.load(tess_dir / "tess_local_masks_u8.npy")
    labels = df["label"].to_numpy(dtype=np.int64)
    sp = df["split"].to_numpy(dtype=str)

    tr_idx = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")

    train_ds = ExoplanetLightCurveDataset(gv, gm, lv, lm, labels, tr_idx, train=True)
    val_ds = ExoplanetLightCurveDataset(gv, gm, lv, lm, labels, va_idx, train=False)
    test_ds = ExoplanetLightCurveDataset(gv, gm, lv, lm, labels, te_idx, train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    counts = np.maximum(np.bincount(labels[tr_idx], minlength=len(config.LC_CLASS_NAMES)), 1).astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(counts)
    cls_weights = torch.from_numpy(inv_sqrt / inv_sqrt.mean()).to(device)

    model: nn.Module = TransitPatchTST().to(device) if is_patchtst else DualViewResNet1D().to(device)
    criterion = SoftTargetFocalLoss(
        num_classes=len(config.LC_CLASS_NAMES), gamma=1.5, label_smoothing=0.02, class_weights=cls_weights
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    warmup = min(5, max(1, n_epochs // 10))
    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, n_epochs - warmup))
        return 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_epoch = 0
    best_val_pr = -1.0
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_val_pr = float(state.get("best_val_pr", -1.0))

    for epoch in range(start_epoch, n_epochs):
        model.train()
        for b_gv, b_gm, b_lv, b_lm, b_y in train_loader:
            b_gv = b_gv.to(device, non_blocking=True)
            b_gm = b_gm.to(device, non_blocking=True)
            b_lv = b_lv.to(device, non_blocking=True)
            b_lm = b_lm.to(device, non_blocking=True)
            b_y = b_y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(b_gv, b_gm, b_lv, b_lm)
                logits, ens_logits = out[0], out[1]
                loss_h = sum(criterion(ens_logits[:, h], b_y) for h in range(ens_logits.size(1))) / ens_logits.size(1)
                loss = 0.5 * criterion(logits, b_y) + 0.5 * loss_h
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

        val_probs, _, val_y, _ = evaluate_transit_model(model, val_loader, device)
        val_m = compute_transit_metrics(val_y, val_probs)
        val_score = val_m["pr_auc"]

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_pr": max(best_val_pr, val_score),
            "model_type": model_type,
        }
        save_atomic_checkpoint(state, last_ckpt)
        if val_score > best_val_pr:
            best_val_pr = val_score
            save_atomic_checkpoint(state, best_ckpt)

    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    test_probs, test_std, test_y, latency_ms = evaluate_transit_model(model, test_loader, device)
    m = compute_transit_metrics(test_y, test_probs)
    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)

    result = {
        "model": "PatchTST Transformer" if is_patchtst else "Dual-View 1D-ResNet",
        "paradigm": "transformer" if is_patchtst else "cnn1d",
        "params_m": round(params_m, 2),
        "pr_auc": m["pr_auc"],
        "roc_auc": m["roc_auc"],
        "recall_at_1pct_fpr": m["recall_at_1pct_fpr"],
        "macro_f1": m["macro_f1"],
        "ece": m["ece"],
        "nll": m["nll"],
        "mean_epistemic_std": float(test_std.mean()),
        "eval_latency_ms": round(latency_ms, 3),
        "best_val_pr_auc": best_val_pr,
    }
    np.save(ckpt_dir / "test_probs.npy", test_probs.astype(np.float32))
    np.save(ckpt_dir / "test_epistemic_std.npy", test_std.astype(np.float32))
    (ckpt_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, f"checkpoints/{ckpt_name}")
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 2: Train Dual-View 1D-ResNet and PatchTST.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--model", choices=["both", "resnet1d", "patchtst"], default="both")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out: dict[str, Any] = {}
    if args.model in ("both", "resnet1d"):
        out["resnet1d"] = train_exoplanet_model(
            "resnet1d", work_dir=args.work_dir, epochs=args.epochs, batch_size=args.batch_size
        )
    if args.model in ("both", "patchtst"):
        out["patchtst"] = train_exoplanet_model(
            "patchtst", work_dir=args.work_dir, epochs=args.epochs, batch_size=args.batch_size
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
