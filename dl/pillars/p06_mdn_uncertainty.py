"""Pillar 6 — 3-Seed Conditional Truncated MDN Ensemble & Deep Uncertainty (Run R8).

Replaces spline normalizing flows (``zuko``/``nflows``) with an ONNX opset-18-native
3-seed Conditional Mixture Density Network (MDN) Ensemble (``K=10`` Gaussians/seed = 30
total components over ``[0.0, 0.45]``) trained strictly in FP32:
- Exact truncated-normal NLL on ``[0.0, 0.45]`` via ``torch.special.ndtr`` during training.
- Post-hoc scalar spread temperature ``sigma_temp`` fitted strictly on held-out ``val``
  and baked directly into the ONNX serving graph.
- Pure standard ONNX opset 18 forward graph (``Gemm``, ``LayerNormalization``, ``Sigmoid``,
  ``Softmax``, ``Sub``, ``Div``, ``Mul``, ``Exp``, ``ReduceSum``, ``Sqrt`` — zero custom ops)
  evaluating the 240-bin posterior PDF and Law-of-Total-Variance decomposition
  (``aleatoric_std`` vs. ``epistemic_std``) in ``< 1.5 ms`` on CPU.
- Offline ``T=16`` MC Dropout vs. Single-Head vs. 3-Head Ensemble calibration audit.

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p06_mdn_uncertainty --work-dir /content/cosmosight_work
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dl import config
from dl.eval.astro_metrics import compute_ece, compute_posterior_calibration
from dl.pillars.p01_vision_backbones import (
    ConvNeXtMorphologyNet,
    GalaxyMorphologyDataset,
    load_shared_image_norm_stats,
    maybe_sync_checkpoints_to_hf,
    save_atomic_checkpoint,
)
from dl.pillars.p02_exoplanet_seq import ExoplanetLightCurveDataset, TransitPatchTST


# ---------------------------------------------------------------------------
# 1. Single-Linear Pre-LN Residual MDN Member (~205K params; 3 seeds ≈ 615K = 2.6 MB FP32)
# ---------------------------------------------------------------------------
class _SingleLinearResBlock(nn.Module):
    """Compact Pre-LN residual block: ``x + Dropout(SiLU(Linear(LN(x))))``."""

    def __init__(self, dim: int = 256, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(F.silu(self.fc(self.norm(x))))


class ConditionalMDNMember(nn.Module):
    """Single MDN member mapping 256-D AstroCLIP embeddings to K=10 Gaussian parameters."""

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 256,
        n_components: int = 10,
        dropout: float = 0.15,
        z_max: float = config.Z_GRID_MAX,
        sigma_min: float = 0.003,
        sigma_max: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_components = n_components
        self.z_max = float(z_max)
        self.sigma_min = float(sigma_min)
        self.sigma_span = float(sigma_max - sigma_min)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = _SingleLinearResBlock(hidden_dim, dropout=dropout)
        self.res2 = _SingleLinearResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, n_components * 3)

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.res2(self.res1(self.in_proj(embedding)))
        raw = self.head(h)  # (B, 3*K)
        alpha, u, v = torch.chunk(raw, 3, dim=-1)
        pi = F.softmax(alpha, dim=-1)
        mu = self.z_max * torch.sigmoid(u)
        sigma = self.sigma_min + self.sigma_span * torch.sigmoid(v)
        return pi, mu, sigma


def truncated_mdn_nll(
    pi: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    z_true: torch.Tensor,
    z_min: float = config.Z_GRID_MIN,
    z_max: float = config.Z_GRID_MAX,
    entropy_weight: float = 0.005,
) -> torch.Tensor:
    """Exact FP32 truncated-normal mixture NLL on ``[z_min, z_max]`` + anti-collapse entropy reg."""
    z = z_true.float().unsqueeze(-1)  # (B, 1)
    s = sigma.float().clamp(min=1e-4)
    m = mu.float()
    p = pi.float().clamp(min=1e-8)

    log_norm_const = -0.5 * math.log(2.0 * math.pi) - torch.log(s) - 0.5 * ((z - m) / s).pow(2)
    cdf_hi = torch.special.ndtr((z_max - m) / s)
    cdf_lo = torch.special.ndtr((z_min - m) / s)
    trunc_mass = (cdf_hi - cdf_lo).clamp(min=1e-7)

    log_comp = torch.log(p) + log_norm_const - torch.log(trunc_mass)
    nll = -torch.logsumexp(log_comp, dim=-1).mean()
    # Anti-collapse entropy regularizer (minimizing sum(pi * log pi) maximizes entropy)
    ent_reg = (p * torch.log(p)).sum(dim=-1).mean()
    return nll + entropy_weight * ent_reg


# ---------------------------------------------------------------------------
# 2. 3-Seed Conditional MDN Ensemble (Exact ONNX Opset 18 Serving Contract)
# ---------------------------------------------------------------------------
class ConditionalMDNEnsemble(nn.Module):
    """3-Seed Conditional MDN Ensemble exporting 8 standard-op ONNX opset 18 tensors."""

    def __init__(
        self,
        in_dim: int = 256,
        n_members: int = 3,
        n_components: int = 10,
        z_min: float = config.Z_GRID_MIN,
        z_max: float = config.Z_GRID_MAX,
        n_grid_bins: int = config.Z_GRID_BINS,
    ) -> None:
        super().__init__()
        self.n_members = n_members
        self.n_components = n_components
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.dz = (self.z_max - self.z_min) / float(n_grid_bins)

        self.members = nn.ModuleList(
            [ConditionalMDNMember(in_dim=in_dim, n_components=n_components, z_max=z_max) for _ in range(n_members)]
        )
        # Baked 240-bin bin-center grid: linspace(0.0009375, 0.4490625, 240)
        grid = torch.linspace(self.z_min + 0.5 * self.dz, self.z_max - 0.5 * self.dz, n_grid_bins, dtype=torch.float32)
        self.register_buffer("z_grid", grid)
        # Validation-calibrated spread temperature baked directly into ONNX graph
        self.register_buffer("sigma_temp", torch.ones(1, dtype=torch.float32))

    def forward(
        self, embedding: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Pure standard-op ONNX forward evaluating 240-bin PDF & Law-of-Total-Variance split.

        Returns exact 8-output serving contract:
            ``(z_grid[240], pdf[B,240], z_mean[B], aleatoric_std[B], epistemic_std[B],
               components_pi[B,30], components_mu[B,30], components_sigma[B,30])``
        """
        pis, mus, sigs = [], [], []
        member_means = []
        member_vars = []
        grid = self.z_grid  # (240,)
        g_row = grid.view(1, 1, -1)  # (1, 1, 240)
        temp = self.sigma_temp.clamp(min=0.5, max=2.5)
        inv_sqrt_2pi = 0.3989422804014327

        member_pdfs = []
        for member in self.members:
            pi_m, mu_m, sig_raw = member(embedding)  # (B, 10)
            sig_m = sig_raw * temp
            pis.append(pi_m / float(self.n_members))
            mus.append(mu_m)
            sigs.append(sig_m)

            # Evaluate member PDF directly on truncated 240-bin grid using standard arithmetic ops
            diff = (g_row - mu_m.unsqueeze(-1)) / sig_m.unsqueeze(-1)  # (B, 10, 240)
            comp_pdf = (inv_sqrt_2pi / sig_m.unsqueeze(-1)) * torch.exp(-0.5 * diff * diff)
            p_raw = (pi_m.unsqueeze(-1) * comp_pdf).sum(dim=1)  # (B, 240)
            norm = p_raw.sum(dim=-1, keepdim=True) * self.dz + 1e-12
            p_m = p_raw / norm  # exact truncated PDF normalized on [0.0, 0.45]
            member_pdfs.append(p_m)

            # Member posterior mean & variance on [0.0, 0.45]
            w_m = p_m * self.dz  # (B, 240), sums to 1
            mean_m = (w_m * grid.unsqueeze(0)).sum(dim=-1)  # (B,)
            var_m = (w_m * (grid.unsqueeze(0) - mean_m.unsqueeze(-1)).pow(2)).sum(dim=-1)
            member_means.append(mean_m)
            member_vars.append(var_m)

        pdf = torch.stack(member_pdfs, dim=0).mean(dim=0)  # (B, 240)
        means_stack = torch.stack(member_means, dim=0)     # (M, B)
        vars_stack = torch.stack(member_vars, dim=0)       # (M, B)

        z_mean = means_stack.mean(dim=0)
        aleatoric_var = vars_stack.mean(dim=0)
        epistemic_var = ((means_stack - z_mean.unsqueeze(0)).pow(2)).mean(dim=0)

        aleatoric_std = torch.sqrt(aleatoric_var + 1e-8)
        epistemic_std = torch.sqrt(epistemic_var + 1e-8)

        components_pi = torch.cat(pis, dim=-1)    # (B, 30)
        components_mu = torch.cat(mus, dim=-1)    # (B, 30)
        components_sigma = torch.cat(sigs, dim=-1)  # (B, 30)

        return (
            self.z_grid,
            pdf,
            z_mean,
            aleatoric_std,
            epistemic_std,
            components_pi,
            components_mu,
            components_sigma,
        )

    def fit_val_spread_temperature(
        self, emb_val: torch.Tensor, z_val: torch.Tensor
    ) -> float:
        """Calibrate scalar spread multiplier ``sigma_temp`` on held-out ``val`` via 1D grid search."""
        self.eval()
        with torch.no_grad():
            pis, mus, sigs = [], [], []
            for m in self.members:
                pi_m, mu_m, sig_m = m(emb_val)
                pis.append(pi_m / float(self.n_members))
                mus.append(mu_m)
                sigs.append(sig_m)
            pi_all = torch.cat(pis, dim=-1)
            mu_all = torch.cat(mus, dim=-1)
            sig_all = torch.cat(sigs, dim=-1)

            best_t = 1.0
            best_nll = float("inf")
            for t in np.linspace(0.7, 2.0, 53):
                loss = float(
                    truncated_mdn_nll(pi_all, mu_all, sig_all * float(t), z_val, entropy_weight=0.0).item()
                )
                if loss < best_nll:
                    best_nll = loss
                    best_t = float(t)
            self.sigma_temp.fill_(best_t)
        return best_t


# ---------------------------------------------------------------------------
# 3. Offline Epistemic Uncertainty Audit (Single-Head vs MC Dropout T=16 vs 3-Head)
# ---------------------------------------------------------------------------
def _enable_dropout_only(module: nn.Module) -> None:
    module.eval()
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def run_offline_epistemic_audit(
    work_dir: str | Path | None, device: torch.device, mc_passes: int = 16
) -> list[dict[str, Any]]:
    """Compare Single-Head vs MC Dropout (T=16) vs 3-Head Ensemble on ConvNeXt-Tiny & PatchTST."""
    dirs = config.get_work_subdirs(work_dir)
    records: list[dict[str, Any]] = []

    # 1. ConvNeXt-Tiny audit on GZ10 Test
    cn_ckpt = dirs["checkpoints"] / "r2b_convnext_tiny" / "best.pt"
    gz_dir = dirs["curated"] / "gz10"
    if cn_ckpt.exists() and (gz_dir / "gz10_catalog.parquet").exists():
        df_gz = pd.read_parquet(gz_dir / "gz10_catalog.parquet")
        rgb_gz = np.load(gz_dir / "gz10_rgb_uint8.npy", mmap_mode="r")
        te_idx = np.flatnonzero((df_gz["split"] == "test").to_numpy())[:1000]
        ch_mean, ch_std, _ = load_shared_image_norm_stats(work_dir)
        loader = DataLoader(
            GalaxyMorphologyDataset(rgb_gz, df_gz["label"].to_numpy(), te_idx, ch_mean, ch_std, train=False),
            batch_size=64,
        )
        model = ConvNeXtMorphologyNet("convnext_tiny.fb_in22k_ft_in1k", pretrained=False).to(device)
        model.load_state_dict(torch.load(cn_ckpt, map_location=device, weights_only=False)["model"])

        model.eval()
        p_single, p_ens, ys = [], [], []
        for x, y in loader:
            x = x.to(device)
            logits, ens_logits, _, _ = model(x)
            p_single.append(F.softmax(ens_logits[:, 0].float(), dim=-1).cpu().numpy())
            p_ens.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            ys.append(y.numpy())
        y_arr = np.concatenate(ys)

        # MC Dropout T=16 passes on head 0
        _enable_dropout_only(model)
        p_mc_acc = None
        for _ in range(mc_passes):
            cur = []
            for x, _ in loader:
                _, ens_logits, _, _ = model(x.to(device))
                cur.append(F.softmax(ens_logits[:, 0].float(), dim=-1).cpu().numpy())
            cur_arr = np.concatenate(cur)
            p_mc_acc = cur_arr if p_mc_acc is None else (p_mc_acc + cur_arr)
        p_mc = p_mc_acc / float(mc_passes)

        for method, probs in (
            ("single_head", np.concatenate(p_single)),
            ("mc_dropout_16", p_mc),
            ("ensemble_3head", np.concatenate(p_ens)),
        ):
            cal = compute_ece(y_arr, probs)
            records.append({"model": "ConvNeXt-Tiny", "method": method, **cal})

    # 2. PatchTST audit on TESS Test
    pt_ckpt = dirs["checkpoints"] / "r5_patchtst" / "best.pt"
    tess_dir = dirs["curated"] / "tess"
    if pt_ckpt.exists() and (tess_dir / "tess_catalog.parquet").exists():
        df_t = pd.read_parquet(tess_dir / "tess_catalog.parquet")
        te_idx = np.flatnonzero((df_t["split"] == "test").to_numpy())[:1000]
        loader = DataLoader(
            ExoplanetLightCurveDataset(
                np.load(tess_dir / "tess_global_views_f32.npy", mmap_mode="r"),
                np.load(tess_dir / "tess_global_masks_u8.npy", mmap_mode="r"),
                np.load(tess_dir / "tess_local_views_f32.npy", mmap_mode="r"),
                np.load(tess_dir / "tess_local_masks_u8.npy", mmap_mode="r"),
                df_t["label"].to_numpy(),
                te_idx,
                train=False,
            ),
            batch_size=128,
        )
        ptst = TransitPatchTST().to(device)
        ptst.load_state_dict(torch.load(pt_ckpt, map_location=device, weights_only=False)["model"])
        ptst.eval()
        p_single, p_ens, ys = [], [], []
        for gv, gm, lv, lm, y in loader:
            logits, ens_logits, _, _ = ptst(gv.to(device), gm.to(device), lv.to(device), lm.to(device))
            p_single.append(F.softmax(ens_logits[:, 0].float(), dim=-1).cpu().numpy())
            p_ens.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            ys.append(y.numpy())
        y_arr = np.concatenate(ys)

        _enable_dropout_only(ptst)
        p_mc_acc = None
        for _ in range(mc_passes):
            cur = []
            for gv, gm, lv, lm, _ in loader:
                _, ens_logits, _, _ = ptst(gv.to(device), gm.to(device), lv.to(device), lm.to(device))
                cur.append(F.softmax(ens_logits[:, 0].float(), dim=-1).cpu().numpy())
            cur_arr = np.concatenate(cur)
            p_mc_acc = cur_arr if p_mc_acc is None else (p_mc_acc + cur_arr)
        p_mc = p_mc_acc / float(mc_passes)

        for method, probs in (
            ("single_head", np.concatenate(p_single)),
            ("mc_dropout_16", p_mc),
            ("ensemble_3head", np.concatenate(p_ens)),
        ):
            cal = compute_ece(y_arr, probs)
            records.append({"model": "PatchTST Transformer", "method": method, **cal})

    return records


# ---------------------------------------------------------------------------
# 4. Run R8 Training Loop (Strict FP32, 3 Independent Seeds)
# ---------------------------------------------------------------------------
def train_redshift_mdn_ensemble(
    work_dir: str | Path | None = None,
    epochs: int = 60,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    run_mc_audit: bool = True,
) -> dict[str, Any]:
    """Train 3-seed Conditional Truncated MDN Ensemble on frozen AstroCLIP image embeddings."""
    dirs = config.get_work_subdirs(work_dir)
    clip_dir = dirs["checkpoints"] / "r6_astroclip"
    ckpt_dir = dirs["checkpoints"] / "r8_redshift_mdn"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr_npz = np.load(clip_dir / "embeddings_train.npz")
    va_npz = np.load(clip_dir / "embeddings_val.npz")
    te_npz = np.load(clip_dir / "embeddings_test.npz")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr = torch.from_numpy(tr_npz["emb_img"]).float()
    y_tr = torch.from_numpy(tr_npz["z_true"]).float()
    x_va = torch.from_numpy(va_npz["emb_img"]).float().to(device)
    y_va = torch.from_numpy(va_npz["z_true"]).float().to(device)
    x_te = torch.from_numpy(te_npz["emb_img"]).float().to(device)
    y_te_np = te_npz["z_true"].astype(np.float64)

    ensemble = ConditionalMDNEnsemble(in_dim=x_tr.size(1), n_members=3, n_components=10).to(device)

    for m_idx, seed in enumerate(config.ENSEMBLE_SEEDS):
        config.seed_everything(seed)
        member = ensemble.members[m_idx]
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_w = None
        for _ in range(epochs):
            member.train()
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                pi, mu, sig = member(bx)
                loss = truncated_mdn_nll(pi, mu, sig, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                opt.step()
            sch.step()

            member.eval()
            with torch.no_grad():
                vp, vm, vs = member(x_va)
                vnll = float(truncated_mdn_nll(vp, vm, vs, y_va, entropy_weight=0.0).item())
            if vnll < best_val:
                best_val = vnll
                best_w = {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}

        if best_w is not None:
            member.load_state_dict(best_w)

    # Fit post-hoc scalar spread temperature strictly on held-out validation split
    sigma_temp = ensemble.fit_val_spread_temperature(x_va, y_va)
    best_ckpt = ckpt_dir / "best.pt"
    save_atomic_checkpoint({"model": ensemble.state_dict(), "sigma_temp": sigma_temp}, best_ckpt)

    # Evaluate on locked Test split
    ensemble.eval()
    with torch.no_grad():
        z_grid, pdf, z_mean, ale_std, epi_std, c_pi, c_mu, c_sig = ensemble(x_te)

    cal = compute_posterior_calibration(
        z_true=y_te_np,
        z_grid=z_grid.cpu().numpy(),
        pdfs=pdf.cpu().numpy(),
        components_pi=c_pi.cpu().numpy(),
        components_mu=c_mu.cpu().numpy(),
        components_sigma=c_sig.cpu().numpy(),
    )
    epistemic_audit = run_offline_epistemic_audit(work_dir, device) if run_mc_audit else []

    np.savez(
        ckpt_dir / "test_posteriors.npz",
        indices=te_npz["indices"],
        z_grid=z_grid.cpu().numpy(),
        pdf=pdf.cpu().numpy().astype(np.float32),
        z_mean=z_mean.cpu().numpy().astype(np.float32),
        aleatoric_std=ale_std.cpu().numpy().astype(np.float32),
        epistemic_std=epi_std.cpu().numpy().astype(np.float32),
    )

    metrics = {
        **cal,
        "val_sigma_temp": round(sigma_temp, 4),
        "params_m": round(sum(p.numel() for p in ensemble.parameters()) / 1e6, 3),
        "epistemic_audit": epistemic_audit,
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, "checkpoints/r8_redshift_mdn")
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 6: Train 3-seed Truncated Conditional MDN Ensemble.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--skip-mc-audit", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(
        json.dumps(
            train_redshift_mdn_ensemble(
                work_dir=args.work_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                run_mc_audit=not args.skip_mc_audit,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
