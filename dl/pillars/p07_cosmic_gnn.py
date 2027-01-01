"""Pillar 7 — Non-Leaking Cosmic Web Environment Graph Neural Networks (Run R9).

Models physical galaxy environmental quenching and galactic conformity in the
spectroscopic-redshift catalog regime over disjoint per-split 3D comoving cylindrical
graphs (``r_p <= 2.0 Mpc``, ``|dv| <= 1000 km/s``, ``k <= 12``, ``edge_attr[E, 4]``):
- Target: ``is_quenched_spec`` (``D_n(4000) >= 1.60`` and ``EW(Halpha) < 3.0 A`` from
  each galaxy's own DESI vacuum spectrum — zero spatial coordinates in target).
- Node Features (260-D): 256-D frozen ``astroclip_img`` embedding + Train-standardized
  ``[abs_mag_r, log_shape_r_kpc, ellipticity, z]`` (zero spectral flux ratios in input).
- Architectures (strict FP32):
  1. ``IsolatedNodeMLP`` (~140K params) — single-galaxy baseline without graph edges.
  2. ``ResidualCosmicGraphSAGE`` (~260K params) — ``f_self(x_i) + gamma * f_SAGE(G, h_env)``.
  3. ``ResidualCosmicGATv2`` (~290K params) — ``f_self(x_i) + gamma * f_GATv2(G, h_env, edge_attr)``
     with Layer-2 dynamic edge attention export (``gatv2_attn_weight``) for Workspace 1.
- Reports AUROC, PR-AUC, and F1 on **Full Test**, **Interior Volume-Limited Core**
  (``z <= 0.22``, ``>= 1.5 Mpc`` from split border), and a **Photometric Ablation**
  (replacing ``abs_mag_r, log_shape_r_kpc, z`` with apparent ``mag_r, log1p(shape_r)``).

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p07_cosmic_gnn --work-dir /content/cosmosight_work
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.nn import GATv2Conv, SAGEConv

from dl import config
from dl.pillars.p01_vision_backbones import maybe_sync_checkpoints_to_hf, save_atomic_checkpoint


# ---------------------------------------------------------------------------
# 1. Three Compared Models (Isolated MLP vs Residual GraphSAGE vs Residual GATv2)
# ---------------------------------------------------------------------------
class IsolatedNodeMLP(nn.Module):
    """Single-galaxy node classifier without cosmic-web neighborhood context (~140K params)."""

    def __init__(self, in_dim: int = 260, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _NeighborEnvEncoder(nn.Module):
    """Project each node's 260-D features + self probability into a compact neighbor message."""

    def __init__(self, in_dim: int = 260, hidden_dim: int = 128) -> None:
        super().__init__()
        scalar_dim = max(1, in_dim - 256)
        self.img_proj = nn.Sequential(nn.Linear(256, 32), nn.LayerNorm(32), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(1 + scalar_dim + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, self_prob: torch.Tensor) -> torch.Tensor:
        img_part = self.img_proj(x[:, :256])
        scalar_part = x[:, 256:]
        return self.fuse(torch.cat([self_prob.unsqueeze(-1), scalar_part, img_part], dim=-1))


class ResidualCosmicGraphSAGE(nn.Module):
    """Residual Environment-Delta GraphSAGE: ``logit_i = f_self(x_i) + gamma * f_SAGE(...)``."""

    def __init__(self, in_dim: int = 260, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.self_mlp = IsolatedNodeMLP(in_dim=in_dim, dropout=dropout)
        self.env_enc = _NeighborEnvEncoder(in_dim=in_dim, hidden_dim=hidden_dim)
        self.conv1 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.env_head = nn.Linear(hidden_dim, 1)
        self.gamma = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self_logit = self.self_mlp(x)
        h = self.env_enc(x, torch.sigmoid(self_logit.detach()))
        h = h + self.drop(F.gelu(self.norm1(self.conv1(h, edge_index))))
        h = h + self.drop(F.gelu(self.norm2(self.conv2(h, edge_index))))
        env_delta = self.env_head(h).squeeze(-1)
        return self_logit + self.gamma * env_delta


class ResidualCosmicGATv2(nn.Module):
    """Residual Environment-Delta GATv2 with edge-feature attention & Layer-2 weight export."""

    def __init__(
        self,
        in_dim: int = 260,
        hidden_dim: int = 128,
        edge_dim: int = 4,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.self_mlp = IsolatedNodeMLP(in_dim=in_dim, dropout=0.25)
        self.env_enc = _NeighborEnvEncoder(in_dim=in_dim, hidden_dim=hidden_dim)
        out_per_head = hidden_dim // heads

        self.conv1 = GATv2Conv(
            hidden_dim,
            out_per_head,
            heads=heads,
            concat=True,
            edge_dim=edge_dim,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATv2Conv(
            hidden_dim,
            out_per_head,
            heads=heads,
            concat=True,
            edge_dim=edge_dim,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.env_head = nn.Linear(hidden_dim, 1)
        self.gamma = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward returning logits (or ``(logits, attn_edge_index, head_avg_alpha)``)."""
        self_logit = self.self_mlp(x)
        h = self.env_enc(x, torch.sigmoid(self_logit.detach()))
        h = h + self.drop(F.gelu(self.norm1(self.conv1(h, edge_index, edge_attr=edge_attr))))

        if return_attention:
            h2, (attn_ei, alpha) = self.conv2(
                h, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            h = h + self.drop(F.gelu(self.norm2(h2)))
            logits = self_logit + self.gamma * self.env_head(h).squeeze(-1)
            alpha_mean = alpha.mean(dim=-1)  # head-averaged dynamic attention in [0, 1]
            return logits, attn_ei, alpha_mean

        h2 = self.conv2(h, edge_index, edge_attr=edge_attr)
        h = h + self.drop(F.gelu(self.norm2(h2)))
        return self_logit + self.gamma * self.env_head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 2. Training & Multi-Regime Evaluation (Full Test, Interior Core, Photometric Ablation)
# ---------------------------------------------------------------------------
def _eval_binary_metrics(y_true: np.ndarray, probs: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    yt = y_true[mask].astype(np.int64)
    pr = probs[mask].astype(np.float64)
    if yt.size == 0 or int(yt.sum()) in (0, yt.size):
        return {"auroc": float("nan"), "pr_auc": float("nan"), "f1": float("nan"), "n_eval": int(yt.size)}
    return {
        "auroc": float(roc_auc_score(yt, pr)),
        "pr_auc": float(average_precision_score(yt, pr)),
        "f1": float(f1_score(yt, (pr >= 0.5).astype(np.int64), zero_division=0)),
        "n_eval": int(yt.size),
    }


def _train_single_gnn(
    model: nn.Module,
    graphs: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """Train one GNN/MLP model in strict FP32 with Val AUROC early stopping."""
    config.seed_everything(config.SEED)
    model = model.to(device)

    tr = graphs["train"]
    va = graphs["val"]
    te = graphs["test"]

    y_tr_valid = tr["y"][tr["valid"]]
    n_pos = max(float(y_tr_valid.sum().item()), 1.0)
    n_neg = max(float((y_tr_valid.numel() - n_pos)), 1.0)
    pos_weight = torch.tensor([n_neg / n_pos], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_auc = -1.0
    best_state = None
    no_improve = 0

    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(tr["x"], tr["edge_index"], tr["edge_attr"])
        loss = criterion(logits[tr["valid"]], tr["y"][tr["valid"]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(va["x"], va["edge_index"], va["edge_attr"])
            va_probs = torch.sigmoid(va_logits).cpu().numpy()
        va_m = _eval_binary_metrics(va["y"].cpu().numpy(), va_probs, va["valid"].cpu().numpy())
        score = va_m["auroc"] if np.isfinite(va_m["auroc"]) else 0.0
        if score > best_val_auc:
            best_val_auc = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_probs = torch.sigmoid(model(va["x"], va["edge_index"], va["edge_attr"])).cpu().numpy()
        te_probs = torch.sigmoid(model(te["x"], te["edge_index"], te["edge_attr"])).cpu().numpy()
    return model, va_probs, te_probs


def _assemble_split_graphs(
    df_mmu: pd.DataFrame,
    clip_dir: Path,
    graph_dir: Path,
    norm_stats: dict[str, Any],
    device: torch.device,
    photometric_only: bool = False,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, np.ndarray]]:
    """Build per-split node feature tensors (260-D or 259-D photometric ablation) + edges."""
    edge_mean = np.asarray(norm_stats.get("edge_attr_mean", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32)
    edge_std = np.maximum(np.asarray(norm_stats.get("edge_attr_std", [1.0, 1.0, 1.0, 1.0]), dtype=np.float32), 1e-6)

    scalar_cols = ["mag_r", "shape_r", "ellipticity"] if photometric_only else ["abs_mag_r", "log_shape_r_kpc", "ellipticity", "z"]
    tr_mask_df = (df_mmu["split"] == "train").to_numpy()
    col_means, col_stds = {}, {}
    for col in scalar_cols:
        vals = df_mmu.loc[tr_mask_df, col].to_numpy(dtype=np.float32)
        if col == "shape_r":
            vals = np.log1p(np.maximum(np.nan_to_num(vals, nan=0.0), 0.0))
        vals = np.nan_to_num(vals, nan=0.0)
        col_means[col] = float(vals.mean())
        col_stds[col] = float(max(vals.std(), 1e-6))

    graphs: dict[str, dict[str, torch.Tensor]] = {}
    meta: dict[str, np.ndarray] = {}

    for sp in ("train", "val", "test"):
        clip_npz = np.load(clip_dir / f"embeddings_{sp}.npz")
        idxs = clip_npz["indices"]
        emb = clip_npz["emb_img"].astype(np.float32)
        sub = df_mmu.iloc[idxs]

        s_cols = []
        for col in scalar_cols:
            v = sub[col].to_numpy(dtype=np.float32)
            if col == "shape_r":
                v = np.log1p(np.maximum(np.nan_to_num(v, nan=0.0), 0.0))
            v = np.nan_to_num(v, nan=col_means[col])
            s_cols.append(((v - col_means[col]) / col_stds[col])[:, None])
        x_np = np.concatenate([emb] + s_cols, axis=1).astype(np.float32)

        epath = graph_dir / f"{sp}_edges.npz"
        enpz = np.load(epath)
        ei = enpz["edge_index"].astype(np.int64)
        ea = enpz["edge_attr"].astype(np.float32)
        if ea.shape[0] > 0:
            ea_norm = (ea - edge_mean[None, :]) / edge_std[None, :]
        else:
            ea_norm = ea

        y_np = sub["is_quenched_spec"].to_numpy(dtype=np.float32)
        valid_np = sub["quench_valid"].to_numpy(dtype=bool)
        interior_np = sub["is_interior_core"].to_numpy(dtype=bool) if "is_interior_core" in sub else valid_np

        graphs[sp] = {
            "x": torch.from_numpy(x_np).to(device),
            "edge_index": torch.from_numpy(ei).to(device),
            "edge_attr": torch.from_numpy(ea_norm).to(device),
            "y": torch.from_numpy(y_np).to(device),
            "valid": torch.from_numpy(valid_np).to(device),
        }
        if sp == "test":
            meta["test_indices"] = idxs
            meta["test_y"] = y_np
            meta["test_valid"] = valid_np
            meta["test_interior_valid"] = valid_np & interior_np
            meta["test_raw_edge_index"] = ei
            meta["test_raw_ang_arcmin"] = enpz["angular_sep_arcmin"]
            meta["test_raw_rp_mpc"] = enpz["comoving_dist_mpc"]
            meta["test_raw_dv_kms"] = enpz["dv_kms"]

    return graphs, meta


def train_cosmic_web_gnns(
    work_dir: str | Path | None = None,
    epochs: int = 100,
    patience: int = 15,
) -> dict[str, Any]:
    """Train Isolated Node-MLP, Residual GraphSAGE, and Residual GATv2 (Run R9)."""
    dirs = config.get_work_subdirs(work_dir)
    mmu_dir = dirs["curated"] / "mmu"
    clip_dir = dirs["checkpoints"] / "r6_astroclip"
    ckpt_dir = dirs["checkpoints"] / "r9_cosmic_gnn"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_mmu = pd.read_parquet(mmu_dir / "mmu_catalog.parquet")
    norm_stats = json.loads((mmu_dir / "mmu_norm_stats.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graphs, meta = _assemble_split_graphs(
        df_mmu, clip_dir, mmu_dir / "cosmic_web_graphs", norm_stats, device, photometric_only=False
    )
    in_dim = int(graphs["train"]["x"].size(1))

    mlp, _, mlp_te_probs = _train_single_gnn(IsolatedNodeMLP(in_dim=in_dim), graphs, device, epochs=epochs, patience=patience)
    sage, _, sage_te_probs = _train_single_gnn(ResidualCosmicGraphSAGE(in_dim=in_dim), graphs, device, epochs=epochs, patience=patience)
    gatv2, _, gat_te_probs = _train_single_gnn(ResidualCosmicGATv2(in_dim=in_dim), graphs, device, epochs=epochs, patience=patience)

    # Extract Layer-2 dynamic GATv2 attention weights strictly for original non-self-loop test edges
    gatv2.eval()
    te_g = graphs["test"]
    with torch.no_grad():
        _, attn_ei, attn_alpha = gatv2(te_g["x"], te_g["edge_index"], te_g["edge_attr"], return_attention=True)
    attn_ei_np = attn_ei.cpu().numpy()
    attn_alpha_np = attn_alpha.cpu().numpy()
    non_self = attn_ei_np[0] != attn_ei_np[1]
    edge_weight_map: dict[tuple[int, int], float] = {
        (int(attn_ei_np[0, i]), int(attn_ei_np[1, i])): float(attn_alpha_np[i])
        for i in np.flatnonzero(non_self)
    }
    raw_ei = meta["test_raw_edge_index"]
    test_edge_weights = np.array(
        [edge_weight_map.get((int(raw_ei[0, i]), int(raw_ei[1, i])), 0.0) for i in range(raw_ei.shape[1])],
        dtype=np.float32,
    )

    leaderboard: list[dict[str, Any]] = []
    for name, mdl, probs in (
        ("Isolated Node-MLP", mlp, mlp_te_probs),
        ("Residual GraphSAGE", sage, sage_te_probs),
        ("Residual GATv2 Cosmic Web", gatv2, gat_te_probs),
    ):
        pm = round(sum(p.numel() for p in mdl.parameters()) / 1e6, 3)
        full_m = _eval_binary_metrics(meta["test_y"], probs, meta["test_valid"])
        core_m = _eval_binary_metrics(meta["test_y"], probs, meta["test_interior_valid"])
        leaderboard.append({"model": name, "regime": "full_test", "params_m": pm, "auroc": full_m["auroc"], "pr_auc": full_m["pr_auc"], "f1": full_m["f1"]})
        leaderboard.append({"model": name, "regime": "interior_core", "params_m": pm, "auroc": core_m["auroc"], "pr_auc": core_m["pr_auc"], "f1": core_m["f1"]})

    # Secondary Photometric-Only Ablation (no redshift in node features)
    photo_graphs, photo_meta = _assemble_split_graphs(
        df_mmu, clip_dir, mmu_dir / "cosmic_web_graphs", norm_stats, device, photometric_only=True
    )
    p_dim = int(photo_graphs["train"]["x"].size(1))
    p_mlp, _, p_mlp_probs = _train_single_gnn(IsolatedNodeMLP(in_dim=p_dim), photo_graphs, device, epochs=epochs, patience=patience)
    p_gat, _, p_gat_probs = _train_single_gnn(ResidualCosmicGATv2(in_dim=p_dim), photo_graphs, device, epochs=epochs, patience=patience)
    for name, mdl, probs in (
        ("Isolated Node-MLP (Photometric)", p_mlp, p_mlp_probs),
        ("Residual GATv2 (Photometric)", p_gat, p_gat_probs),
    ):
        pm = round(sum(p.numel() for p in mdl.parameters()) / 1e6, 3)
        m_p = _eval_binary_metrics(photo_meta["test_y"], probs, photo_meta["test_valid"])
        leaderboard.append({"model": name, "regime": "photometric_ablation", "params_m": pm, "auroc": m_p["auroc"], "pr_auc": m_p["pr_auc"], "f1": m_p["f1"]})

    save_atomic_checkpoint({"model": gatv2.state_dict(), "gamma": float(gatv2.gamma.item())}, ckpt_dir / "gatv2_best.pt")
    save_atomic_checkpoint({"model": mlp.state_dict()}, ckpt_dir / "mlp_best.pt")
    np.savez(
        ckpt_dir / "test_gnn_outputs.npz",
        indices=meta["test_indices"],
        gnn_env_prob=gat_te_probs.astype(np.float32),
        gnn_mlp_prob=mlp_te_probs.astype(np.float32),
        edge_index=raw_ei,
        angular_sep_arcmin=meta["test_raw_ang_arcmin"],
        comoving_dist_mpc=meta["test_raw_rp_mpc"],
        dv_kms=meta["test_raw_dv_kms"],
        gatv2_attn_weight=test_edge_weights,
    )

    result = {
        "gnn_leaderboard": leaderboard,
        "gatv2_learned_gamma": round(float(gatv2.gamma.item()), 4),
        "sage_learned_gamma": round(float(sage.gamma.item()), 4),
    }
    (ckpt_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    maybe_sync_checkpoints_to_hf(ckpt_dir, "checkpoints/r9_cosmic_gnn")
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 7: Train Residual Cosmic Web GNNs.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(json.dumps(train_cosmic_web_gnns(work_dir=args.work_dir, epochs=args.epochs, patience=args.patience), indent=2))


if __name__ == "__main__":
    main()
