"""Pillar 1 — Symmetry-Aware Modern Vision Backbones (Runs R2a, R2b & ViT Backbone).

Implements:
- ``ConvNeXtMorphologyNet``: Modern ConvNet supporting both ``convnext_small`` (Run R2a,
  50.2M leaderboard) and ``convnext_tiny`` (Run R2b, 28.6M serving backbone) with
  **Spatial LayerNorm before global average pooling** (enabling exact pure-NumPy
  Forward-Only CAM matching autograd Grad-CAM within < 1e-4), a 3-head epistemic ensemble,
  and validation L-BFGS temperature scaling baked directly into ``forward()``.
- ``ViTMorphologyNet``: ``vit_small_patch16_224(img_size=128)`` with explicit non-fused
  self-attention capture for native forward ViT Attention Rollout (``[B, 8, 8]``).
- Training recipe: exact D4 dihedral symmetry + reflect-padded shift (±4 px) + Mixup
  (alpha=0.4, p=0.5) + Soft-Target Class-Balanced Focal Loss + 8x D4 TTA + atomic
  per-epoch checkpointing under ``COSMOSIGHT_WORK_DIR`` (headless ``colab-mcp`` safe).

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p01_vision_backbones --work-dir /content/cosmosight_work --backbone both
"""

from __future__ import annotations

import argparse
import json
import os
import time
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
from dl.data.transforms import apply_d4_transform, fit_image_norm_stats
from dl.eval.astro_metrics import compute_classification_metrics


# ---------------------------------------------------------------------------
# Shared Training Utilities (AMP Precision, Atomic Checkpoints, Optional HF Sync)
# ---------------------------------------------------------------------------
def resolve_amp_dtype(device: torch.device) -> torch.dtype | None:
    """Return ``bfloat16`` on Ampere/Ada+ GPUs (L4/A100), ``float16`` on T4, else None."""
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def save_atomic_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Write PyTorch checkpoint atomically via temporary file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def maybe_sync_checkpoints_to_hf(local_dir: Path, path_in_repo: str) -> bool:
    """Optionally upload checkpoints to a private HF Dataset repo when env vars are set."""
    repo = os.environ.get(config.HF_CHECKPOINT_REPO_ENV_VAR, "").strip()
    token = config.get_hf_token()
    if not repo or not token:
        return False
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        repo_id=repo,
        repo_type="dataset",
    )
    return True


def load_shared_image_norm_stats(work_dir: str | Path | None = None) -> tuple[list[float], list[float], str]:
    """Load canonical MMU Train RGB normalization stats (falling back to GZ10 Train if absent)."""
    dirs = config.get_work_subdirs(work_dir)
    mmu_stats = dirs["curated"] / "mmu" / "mmu_norm_stats.json"
    if mmu_stats.exists():
        data = json.loads(mmu_stats.read_text(encoding="utf-8"))
        return list(data["image_channel_mean"]), list(data["image_channel_std"]), "mmu_train"

    gz_dir = dirs["curated"] / "gz10"
    df = pd.read_parquet(gz_dir / "gz10_catalog.parquet")
    rgb = np.load(gz_dir / "gz10_rgb_uint8.npy", mmap_mode="r")
    mean, std = fit_image_norm_stats(rgb[(df["split"] == "train").to_numpy()])
    return mean, std, "gz10_train_fallback"


# ---------------------------------------------------------------------------
# Dataset & Loss
# ---------------------------------------------------------------------------
class GalaxyMorphologyDataset(Dataset):
    """Galaxy10 DECaLS dataset with exact D4 dihedral symmetry and ±4 px reflect shift."""

    def __init__(
        self,
        rgb_uint8: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        channel_mean: list[float],
        channel_std: list[float],
        train: bool = False,
    ) -> None:
        self.rgb = rgb_uint8
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mean = np.asarray(channel_mean, dtype=np.float32)[:, None, None]
        self.std = np.maximum(np.asarray(channel_std, dtype=np.float32)[:, None, None], 1e-6)
        self.train = train

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        idx = int(self.indices[i])
        img_hwc = self.rgb[idx]  # uint8[128, 128, 3]
        img = np.transpose(img_hwc.astype(np.float32) / 255.0, (2, 0, 1))  # (3, 128, 128)
        if self.train:
            k = int(np.random.randint(0, 8))
            img = apply_d4_transform(img, k, channels_first=True)
            dy = int(np.random.randint(-4, 5))
            dx = int(np.random.randint(-4, 5))
            if dy != 0 or dx != 0:
                padded = np.pad(img, ((0, 0), (4, 4), (4, 4)), mode="reflect")
                img = padded[:, 4 + dy : 4 + dy + img.shape[1], 4 + dx : 4 + dx + img.shape[2]]
        img = (img - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(img)), int(self.labels[idx])


class SoftTargetFocalLoss(nn.Module):
    """Class-balanced soft-target Focal Loss supporting Mixup and label smoothing."""

    def __init__(
        self,
        num_classes: int = 10,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 1:
            one_hot = F.one_hot(targets.long(), num_classes=self.num_classes).float()
            if self.label_smoothing > 0.0:
                one_hot = one_hot * (1.0 - self.label_smoothing) + self.label_smoothing / self.num_classes
        else:
            one_hot = targets.float()

        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        focal_mod = (1.0 - p).clamp(min=0.0).pow(self.gamma)
        loss_per_cls = -one_hot * focal_mod * log_p
        if self.class_weights is not None:
            loss_per_cls = loss_per_cls * self.class_weights.unsqueeze(0)
        return loss_per_cls.sum(dim=-1).mean()


def apply_mixup(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    alpha: float = 0.4,
    prob: float = 0.5,
    label_smoothing: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Mixup with probability ``prob`` returning soft one-hot targets."""
    y_oh = F.one_hot(y.long(), num_classes=num_classes).float()
    if label_smoothing > 0.0:
        y_oh = y_oh * (1.0 - label_smoothing) + label_smoothing / num_classes
    if np.random.rand() >= prob or x.size(0) < 2:
        return x, y_oh
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    y_mix = lam * y_oh + (1.0 - lam) * y_oh[perm]
    return x_mix, y_mix


# ---------------------------------------------------------------------------
# 1. ConvNeXt with Spatial LayerNorm (Exact Forward-Only CAM) & 3-Head Ensemble
# ---------------------------------------------------------------------------
class ConvNeXtMorphologyNet(nn.Module):
    """ConvNeXt-Tiny / ConvNeXt-Small with Spatial LayerNorm, 3-head ensemble & baked T.

    Placing ``LayerNorm(768)`` spatially *before* global average pooling makes the linear
    head exact with respect to spatial feature map ``A`` so pure-NumPy Forward-Only CAM
    ``ReLU(sum_c W_{k,c} * A_c(h, w))`` matches backward-pass Grad-CAM within ``< 1e-4``.
    """

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        num_classes: int = len(config.GZ10_CLASS_NAMES),
        pretrained: bool = True,
        drop_path_rate: float = 0.2,
        dropout: float = 0.2,
        n_heads: int = 3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            num_classes=0,
            global_pool="",
        )
        feat_dim = int(self.backbone.num_features)  # 768 for both Tiny and Small
        self.spatial_norm = nn.LayerNorm(feat_dim)

        # Safely copy pretrained head LayerNorm weights when present in timm
        if (
            hasattr(self.backbone, "head")
            and hasattr(self.backbone.head, "norm")
            and self.backbone.head.norm is not None
            and isinstance(self.backbone.head.norm, nn.LayerNorm)
        ):
            with torch.no_grad():
                self.spatial_norm.weight.copy_(self.backbone.head.norm.weight)
                self.spatial_norm.bias.copy_(self.backbone.head.norm.bias)

        # 3 independent epistemic heads initialized with canonical ENSEMBLE_SEEDS
        heads = []
        for idx in range(n_heads):
            gen = torch.Generator().manual_seed(config.ENSEMBLE_SEEDS[idx % len(config.ENSEMBLE_SEEDS)])
            lin = nn.Linear(feat_dim, num_classes)
            nn.init.trunc_normal_(lin.weight, std=0.02, generator=gen)
            nn.init.zeros_(lin.bias)
            heads.append(nn.Sequential(nn.Dropout(dropout), lin))
        self.heads = nn.ModuleList(heads)

        # Validation-calibrated temperature buffer baked directly into forward()
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward returning exact 4-output ONNX serving contract.

        Returns:
            - ``logits``: ``[B, 10]`` temperature-scaled ensemble mean logits
            - ``ensemble_logits``: ``[B, 3, 10]`` temperature-scaled per-head logits
            - ``feature_map``: ``[B, 768, 4, 4]`` post-Spatial-LN feature map
            - ``classifier_weights``: ``[10, 768]`` temperature-scaled mean head weights
        """
        feat = self.backbone.forward_features(image)  # (B, 768, 4, 4)
        # Spatial LayerNorm over channel axis C before global average pooling
        feat_norm = self.spatial_norm(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        pooled = feat_norm.mean(dim=(2, 3))  # (B, 768)

        raw_ens = torch.stack([head(pooled) for head in self.heads], dim=1)  # (B, 3, 10)
        temp = self.temperature.clamp(min=0.05, max=10.0)
        ensemble_logits = raw_ens / temp
        logits = ensemble_logits.mean(dim=1)
        mean_w = torch.stack([head[1].weight for head in self.heads], dim=0).mean(dim=0) / temp
        return logits, ensemble_logits, feat_norm, mean_w

    @torch.no_grad()
    def _collect_val_raw_logits(
        self, loader: DataLoader, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        orig_t = self.temperature.clone()
        self.temperature.fill_(1.0)
        logits_all, targets_all = [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits, _, _, _ = self(x)
            logits_all.append(logits.float().cpu())
            targets_all.append(y.long().cpu())
        self.temperature.copy_(orig_t)
        return torch.cat(logits_all, dim=0), torch.cat(targets_all, dim=0)

    def fit_temperature(self, val_loader: DataLoader, device: torch.device) -> float:
        """Fit validation scalar temperature ``T`` via 50-step L-BFGS minimizing NLL."""
        raw_logits, targets = self._collect_val_raw_logits(val_loader, device)
        log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            t = log_t.exp().clamp(min=0.05, max=10.0)
            loss = F.cross_entropy(raw_logits / t, targets)
            loss.backward()
            return loss

        opt.step(closure)
        best_t = float(log_t.detach().exp().clamp(min=0.05, max=10.0).item())
        with torch.no_grad():
            self.temperature.fill_(best_t)
        return best_t


# ---------------------------------------------------------------------------
# 2. ViT-Small with Explicit Self-Attention Capture (Native Forward Rollout)
# ---------------------------------------------------------------------------
class ExplicitViTAttention(nn.Module):
    """Drop-in replacement for timm ``Attention`` storing explicit softmax attention maps."""

    def __init__(self, orig_attn: nn.Module) -> None:
        super().__init__()
        self.num_heads = int(orig_attn.num_heads)
        self.head_dim = int(orig_attn.head_dim)
        self.scale = float(orig_attn.scale)
        self.qkv = orig_attn.qkv
        self.q_norm = getattr(orig_attn, "q_norm", nn.Identity())
        self.k_norm = getattr(orig_attn, "k_norm", nn.Identity())
        self.attn_drop = orig_attn.attn_drop
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop
        self.last_attn: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        **_kwargs: Any,
    ) -> torch.Tensor:
        del is_causal
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1)
        self.last_attn = attn
        attn_dropped = self.attn_drop(attn)
        out = (attn_dropped @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


def patch_vit_for_explicit_attention(vit_backbone: nn.Module) -> list[ExplicitViTAttention]:
    """Replace all ``block.attn`` layers in a timm ViT with ONNX-safe explicit attention."""
    timm.layers.set_fused_attn(False)
    wrapped: list[ExplicitViTAttention] = []
    for blk in vit_backbone.blocks:
        if not isinstance(blk.attn, ExplicitViTAttention):
            blk.attn = ExplicitViTAttention(blk.attn)
        wrapped.append(blk.attn)
    return wrapped


def compute_vit_attention_rollout(attn_maps: list[torch.Tensor], grid_size: int = 8) -> torch.Tensor:
    """Compute Abnar & Zuidema (2020) Attention Rollout ``[B, grid_size, grid_size]``."""
    b, _, n_tok, _ = attn_maps[0].shape
    eye = torch.eye(n_tok, device=attn_maps[0].device, dtype=attn_maps[0].dtype).unsqueeze(0)
    rollout = eye.expand(b, -1, -1)
    for attn in attn_maps:
        a_bar = attn.mean(dim=1)  # head mean: (B, N, N)
        a_res = 0.5 * a_bar + 0.5 * eye
        a_res = a_res / a_res.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rollout = a_res @ rollout
    cls_to_patches = rollout[:, 0, 1:]  # (B, 64)
    # Min-max normalize each sample to [0, 1] for stable visualization
    c_min = cls_to_patches.min(dim=-1, keepdim=True).values
    c_max = cls_to_patches.max(dim=-1, keepdim=True).values
    normed = (cls_to_patches - c_min) / (c_max - c_min).clamp(min=1e-6)
    return normed.reshape(b, grid_size, grid_size)


class ViTMorphologyNet(nn.Module):
    """``vit_small_patch16_224(img_size=128)`` morphology classifier with native Attention Rollout."""

    def __init__(
        self,
        num_classes: int = len(config.GZ10_CLASS_NAMES),
        img_size: int = config.MODEL_IMAGE_SIZE,
        pretrained: bool = False,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        timm.layers.set_fused_attn(False)
        self.backbone = timm.create_model(
            "vit_small_patch16_224",
            pretrained=pretrained,
            img_size=img_size,
            dynamic_img_size=False,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        self._attn_modules = patch_vit_for_explicit_attention(self.backbone)
        self.grid_size = img_size // 16  # 8 for 128x128
        embed_dim = int(self.backbone.num_features)  # 384
        self.head = nn.Linear(embed_dim, num_classes)

    def load_mae_encoder_weights(self, encoder_state: dict[str, torch.Tensor]) -> None:
        """Load pretrained Pillar 3 AstroMAE encoder weights into ``self.backbone``."""
        missing, unexpected = self.backbone.load_state_dict(encoder_state, strict=False)
        # Re-bind explicit attention list cleanly after load
        self._attn_modules = [blk.attn for blk in self.backbone.blocks]
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading MAE encoder: {unexpected[:5]}")
        _ = missing

    def forward(
        self, image: torch.Tensor, return_rollout: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(image)  # (B, 384) [CLS] token
        logits = self.head(feat)
        if not return_rollout:
            return logits
        maps = [m.last_attn for m in self._attn_modules if m.last_attn is not None]
        rollout = compute_vit_attention_rollout(maps, grid_size=self.grid_size)
        return logits, rollout


# ---------------------------------------------------------------------------
# 3. 8x D4 Test-Time Augmentation & Training Loop (Runs R2a & R2b)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_with_d4_tta(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run single-pass or exact 8x D4 TTA evaluation returning ``(probs, targets, throughput_img_s)``."""
    model.eval()
    amp_dtype = resolve_amp_dtype(device)
    probs_list, targets_list = [], []
    n_samples = 0
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        n_samples += x.size(0)
        if not use_tta:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
            p = F.softmax(logits.float(), dim=-1)
        else:
            p_acc = None
            for k in range(8):
                x_k = torch.rot90(x, k=k % 4, dims=(-2, -1))
                if k >= 4:
                    x_k = torch.flip(x_k, dims=(-1,))
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = model(x_k)
                    logits = out[0] if isinstance(out, tuple) else out
                pk = F.softmax(logits.float(), dim=-1)
                p_acc = pk if p_acc is None else (p_acc + pk)
            p = p_acc / 8.0
        probs_list.append(p.cpu().numpy())
        targets_list.append(y.numpy())

    elapsed = max(time.perf_counter() - t0, 1e-6)
    return np.concatenate(probs_list, axis=0), np.concatenate(targets_list, axis=0), float(n_samples / elapsed)


def train_convnext_run(
    backbone_variant: str = "tiny",
    work_dir: str | Path | None = None,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    weight_decay: float = 0.05,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Train ConvNeXt-Tiny (serving) or ConvNeXt-Small (leaderboard) on Galaxy10 DECaLS."""
    config.seed_everything(config.SEED)
    dirs = config.get_work_subdirs(work_dir)
    gz_dir = dirs["curated"] / "gz10"
    ckpt_name = "r2b_convnext_tiny" if backbone_variant == "tiny" else "r2a_convnext_small"
    ckpt_dir = dirs["checkpoints"] / ckpt_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    timm_id = (
        "convnext_tiny.fb_in22k_ft_in1k"
        if backbone_variant == "tiny"
        else "convnext_small.fb_in22k_ft_in1k"
    )
    display_name = "ConvNeXt-Tiny (Serving)" if backbone_variant == "tiny" else "ConvNeXt-Small"

    df = pd.read_parquet(gz_dir / "gz10_catalog.parquet")
    rgb = np.load(gz_dir / "gz10_rgb_uint8.npy")  # ~0.87 GB fits cleanly in Colab RAM
    labels = df["label"].to_numpy(dtype=np.int64)
    sp = df["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(sp == "train")
    va_idx = np.flatnonzero(sp == "val")
    te_idx = np.flatnonzero(sp == "test")

    ch_mean, ch_std, norm_source = load_shared_image_norm_stats(work_dir)

    train_ds = GalaxyMorphologyDataset(rgb, labels, tr_idx, ch_mean, ch_std, train=True)
    val_ds = GalaxyMorphologyDataset(rgb, labels, va_idx, ch_mean, ch_std, train=False)
    test_ds = GalaxyMorphologyDataset(rgb, labels, te_idx, ch_mean, ch_std, train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    # Inverse-square-root Train class weights (normalized to mean 1.0)
    counts = np.maximum(np.bincount(labels[tr_idx], minlength=len(config.GZ10_CLASS_NAMES)), 1).astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(counts)
    cls_weights = torch.from_numpy(inv_sqrt / inv_sqrt.mean()).to(device)

    model = ConvNeXtMorphologyNet(backbone_name=timm_id, pretrained=pretrained).to(device)
    criterion = SoftTargetFocalLoss(
        num_classes=len(config.GZ10_CLASS_NAMES), gamma=2.0, label_smoothing=0.05, class_weights=cls_weights
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    warmup_epochs = min(3, max(1, epochs // 10))
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_epoch = 0
    best_val_f1 = -1.0
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_val_f1 = float(state.get("best_val_f1", -1.0))

    for epoch in range(start_epoch, epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_mix, y_mix = apply_mixup(x, y, num_classes=len(config.GZ10_CLASS_NAMES), alpha=0.4, prob=0.5)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, ens_logits, _, _ = model(x_mix)
                # Train all 3 ensemble heads jointly so each captures epistemic diversity
                loss_heads = sum(criterion(ens_logits[:, h], y_mix) for h in range(ens_logits.size(1))) / ens_logits.size(1)
                loss = 0.5 * criterion(logits, y_mix) + 0.5 * loss_heads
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

        val_probs, val_y, _ = predict_with_d4_tta(model, val_loader, device, use_tta=False)
        val_m = compute_classification_metrics(val_y, val_probs)
        val_f1 = val_m["macro_f1"]

        ckpt_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_f1": max(best_val_f1, val_f1),
            "backbone_name": timm_id,
            "channel_mean": ch_mean,
            "channel_std": ch_std,
        }
        save_atomic_checkpoint(ckpt_state, last_ckpt)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_atomic_checkpoint(ckpt_state, best_ckpt)

    # Load best checkpoint, calibrate Val temperature baked into forward(), evaluate 1x & 8x TTA
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    fitted_t = model.fit_temperature(val_loader, device)
    best_state["model"] = model.state_dict()
    best_state["temperature"] = fitted_t
    save_atomic_checkpoint(best_state, best_ckpt)

    probs_1x, test_y, thr_1x = predict_with_d4_tta(model, test_loader, device, use_tta=False)
    probs_8x, _, thr_8x = predict_with_d4_tta(model, test_loader, device, use_tta=True)
    m_1x = compute_classification_metrics(test_y, probs_1x)
    m_8x = compute_classification_metrics(test_y, probs_8x)

    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)
    result = {
        "model": display_name,
        "backbone_id": timm_id,
        "paradigm": "cnn",
        "is_serving": backbone_variant == "tiny",
        "params_m": round(params_m, 2),
        "macro_f1": m_8x["macro_f1"],
        "top1_acc": m_8x["top1_acc"],
        "merger_pr_auc": m_8x["merger_pr_auc"],
        "ece": m_8x["ece"],
        "nll": m_8x["nll"],
        "brier": m_8x["brier"],
        "throughput_img_s": round(thr_1x, 1),
        "tta8_throughput_img_s": round(thr_8x, 1),
        "single_pass_macro_f1": m_1x["macro_f1"],
        "val_temperature": round(fitted_t, 4),
        "norm_source": norm_source,
        "best_val_macro_f1": best_val_f1,
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, f"checkpoints/{ckpt_name}")
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 1: Train ConvNeXt-Small & ConvNeXt-Tiny.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--backbone", choices=["both", "small", "tiny"], default="both")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out: dict[str, Any] = {}
    if args.backbone in ("both", "small"):
        out["convnext_small"] = train_convnext_run(
            "small", work_dir=args.work_dir, epochs=args.epochs, batch_size=args.batch_size
        )
    if args.backbone in ("both", "tiny"):
        out["convnext_tiny"] = train_convnext_run(
            "tiny", work_dir=args.work_dir, epochs=args.epochs, batch_size=args.batch_size
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
