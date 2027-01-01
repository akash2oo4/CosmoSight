# CosmoSight

**Multimodal Deep Learning Observatory for Real Astrophysics Surveys**

CosmoSight trains eight deep learning pillars on real public telescope archives (zero synthetic training data, zero spatial or stellar leakage), exports pre-optimized **ONNX opset <!-- metric:opset_version -->18<!-- /metric -->** CPU graphs with **onnxruntime <!-- metric:ort_version -->1.32.0<!-- /metric -->**, and serves an interactive dual-surface web observatory under **<!-- metric:bundle_mb -->229.18 MiB<!-- /metric -->** on disk and **< 450 MB** local serving RSS.

## Highlights

- **Real multi-survey data, strict zero leakage:** Curates DESI Legacy DR10 cutouts, DESI DR1 optical spectra, Galaxy10 DECaLS morphology labels, and NASA TESS 200-second light curves across **20 contiguous Order-4 HEALPix tiles** (`min boundary gap <!-- metric:healpix_gap -->3.6889 deg<!-- /metric -->`, sky overlaps: `<!-- metric:sky_overlap -->0<!-- /metric -->`, star-ID overlaps: `<!-- metric:star_overlap -->0<!-- /metric -->`).
- **Pure CPU inference serving:** FastAPI + DuckDB + ONNX Runtime CPU with **zero** `torch`, `astropy`, `pandas`, `scipy`, or `scikit-learn` imports in `backend/`. Includes a zero-dependency pure-Python **FITS 4.0** reader (multi-extension, `BINTABLE`, `BLANK`/`BSCALE`/`BZERO`, gzip decompression & pixel-bomb guards) and vectorized blind **Box-Least-Squares (BLS)** periodogram for live CSV uploads.
- **Forward-only explainability & calibrated uncertainty:** Exports `(logits, feature_map, classifier_weights)` for pure-NumPy **Forward-CAM**, native ViT attention rollout, PatchTST temporal attention strips, residual GATv2 neighbor edge weights, and a **3-seed Truncated Mixture Density Network (MDN)** producing full 240-bin redshift posteriors with aleatoric/epistemic variance splits.
- **Dual-surface frontend:** Static `design-taste-frontend` showcase at `/` (`GATE: PASS`, `perf.mjs`: `0 FAIL, 0 WARN`) paired with four live Next.js 15 scientific workspaces at `/app/sky`, `/app/universe`, `/app/transits`, and `/app/research`. All Research Lab charts and leaderboards render live from `GET /api/research/benchmarks` with zero hardcoded metric constants.

## Architecture

```mermaid
flowchart LR
  subgraph S1["Real Survey Archives"]
    A["DESI Legacy DR10 + DESI DR1"]
    B["Galaxy10 DECaLS"]
    C["NASA TESS 200 s FFI"]
  end
  subgraph S2["Training (Colab Pro L4 GPU)"]
    D["Disjoint HEALPix & Star-ID Splits"]
    E["8 PyTorch Pillars (P1-P7)"]
    F["ONNX Opset 18 Export & Parity"]
  end
  subgraph S3["Serving (Cloud Run / Local CPU)"]
    G["6 ONNX Models + 5 Zstd Parquets"]
    H["FastAPI + DuckDB + BLAS Retrieval"]
  end
  subgraph S4["Dual-Surface Web (Firebase App Hosting)"]
    I["/ Static Showcase"]
    J["/app/sky, /universe, /transits, /research"]
  end
  A --> D
  B --> D
  C --> D
  D --> E --> F --> G --> H
  H --> J
  I --> J
```

## Showcase

| Surface | Preview |
| :--- | :--- |
| **Landing Showcase (`/`)** | ![CosmoSight landing hero](docs/screenshots/01_landing_hero.webp) |
| **Sky Explorer (`/app/sky`)** | ![Sky Explorer workspace](docs/screenshots/02_sky_explorer.webp) |
| **Latent Universe (`/app/universe`)** | ![3D Latent Universe and AstroCLIP retrieval](docs/screenshots/03_latent_universe.webp) |
| **Exoplanet Transits (`/app/transits`)** | ![NASA TESS Exoplanet Transits lab](docs/screenshots/04_exoplanet_transits.webp) |
| **Research Lab (`/app/research`)** | ![Research Lab live benchmarks](docs/screenshots/05_research_lab.webp) |

## Real Held-Out Benchmarks

> All values below are synced automatically from `data_artifacts/benchmarks/dl_metrics.json` and verified by `scripts/audit_metrics_consistency.py --check`.

### Datasets & Split Audit

| Dataset | Train / Val / Test | Grouping / Audit |
| :--- | :--- | :--- |
| Legacy DR10 + DESI DR1 (MMU) | <!-- metric:mmu_splits -->34,795 / 12,738 / 8,581<!-- /metric --> | Order-4 HEALPix, min gap `<!-- metric:healpix_gap -->3.6889 deg<!-- /metric -->`, overlap `<!-- metric:sky_overlap -->0<!-- /metric -->` |
| Galaxy10 DECaLS | <!-- metric:gz10_splits -->12,169 / 2,615 / 2,631<!-- /metric --> | Spatially disjoint tiles (`321` guard-band dropped) |
| NASA TESS 200 s FFI | <!-- metric:tess_splits -->6,280 / 1,347 / 1,345<!-- /metric --> | `<!-- metric:tess_stars -->6,427<!-- /metric -->` unique stars, star overlap `<!-- metric:star_overlap -->0<!-- /metric -->` |

### Vision Morphology (Galaxy10 DECaLS Test) & AstroMAE SSL

| Model | Macro-F1 | Top-1 Acc | Merger PR-AUC | ECE |
| :--- | :---: | :---: | :---: | :---: |
| ConvNeXt-Small (Leaderboard) | <!-- metric:vis_cns_f1 -->0.8624<!-- /metric --> | <!-- metric:vis_cns_acc -->0.8860<!-- /metric --> | <!-- metric:vis_cns_pr -->0.8779<!-- /metric --> | <!-- metric:vis_cns_ece -->0.0251<!-- /metric --> |
| ConvNeXt-Tiny (Serving) | <!-- metric:vis_cnt_f1 -->0.8600<!-- /metric --> | <!-- metric:vis_cnt_acc -->0.8807<!-- /metric --> | <!-- metric:vis_cnt_pr -->0.8832<!-- /metric --> | <!-- metric:vis_cnt_ece -->0.0301<!-- /metric --> |
| ViT-Small (MAE Pretrained) | <!-- metric:vis_mae_f1 -->0.7807<!-- /metric --> | - | <!-- metric:vis_mae_pr -->0.8388<!-- /metric --> | - |
| ViT-Small (Scratch) | <!-- metric:vis_scr_f1 -->0.7337<!-- /metric --> | - | <!-- metric:vis_scr_pr -->0.7556<!-- /metric --> | - |
| HOG/CAS + LightGBM (Baseline) | <!-- metric:vis_hog_f1 -->0.6839<!-- /metric --> | <!-- metric:vis_hog_acc -->0.7241<!-- /metric --> | <!-- metric:vis_hog_pr -->0.7450<!-- /metric --> | <!-- metric:vis_hog_ece -->0.0277<!-- /metric --> |

- **AstroMAE 10% label efficiency:** `<!-- metric:ssl_10_mae -->0.6211<!-- /metric -->` fine-tuned vs `<!-- metric:ssl_10_scr -->0.4483<!-- /metric -->` scratch (**<!-- metric:ssl_10_delta -->+17.3 pts<!-- /metric -->**). At 100% labels: `<!-- metric:ssl_100_mae -->0.7807<!-- /metric -->` vs `<!-- metric:ssl_100_scr -->0.7337<!-- /metric -->`; frozen `kNN-20`: `<!-- metric:ssl_knn20 -->0.5743<!-- /metric -->`.

### Exoplanet Transit Classification (NASA TESS Test)

| Model | PR-AUC | ROC-AUC | Recall@1%FPR | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| BLS + LightGBM (Baseline) | <!-- metric:seq_bls_pr -->0.5789<!-- /metric --> | <!-- metric:seq_bls_roc -->0.8069<!-- /metric --> | <!-- metric:seq_bls_r1 -->0.1101<!-- /metric --> | <!-- metric:seq_bls_f1 -->0.7331<!-- /metric --> |
| PatchTST Transformer | <!-- metric:seq_ptst_pr -->0.5708<!-- /metric --> | <!-- metric:seq_ptst_roc -->0.8089<!-- /metric --> | <!-- metric:seq_ptst_r1 -->0.0948<!-- /metric --> | <!-- metric:seq_ptst_f1 -->0.7197<!-- /metric --> |
| Dual-View 1D-ResNet | <!-- metric:seq_r1d_pr -->0.5533<!-- /metric --> | <!-- metric:seq_r1d_roc -->0.8179<!-- /metric --> | <!-- metric:seq_r1d_r1 -->0.0367<!-- /metric --> | <!-- metric:seq_r1d_f1 -->0.7294<!-- /metric --> |

### AstroCLIP, Generative Denoiser, Anomaly Scoring & 3-Seed MDN

- **AstroCLIP (`8,581` test pairs):** Image->Spectrum R@1/R@5/R@10 `<!-- metric:clip_i2s_r1 -->2.53%<!-- /metric -->` / `<!-- metric:clip_i2s_r5 -->10.57%<!-- /metric -->` / `<!-- metric:clip_i2s_r10 -->17.25%<!-- /metric -->` (MedR `<!-- metric:clip_i2s_medr -->58.0<!-- /metric -->`); Spectrum->Image `<!-- metric:clip_s2i_r1 -->2.97%<!-- /metric -->` / `<!-- metric:clip_s2i_r5 -->10.36%<!-- /metric -->` / `<!-- metric:clip_s2i_r10 -->17.89%<!-- /metric -->` (MedR `<!-- metric:clip_s2i_medr -->61.0<!-- /metric -->`). Frozen-embedding redshift MLP `sigma_NMAD`: `<!-- metric:clip_mlp_nmad -->0.0193<!-- /metric -->` (`kNN`: `<!-- metric:clip_knn_nmad -->0.0201<!-- /metric -->`), `R^2 = <!-- metric:clip_r2 -->0.8586<!-- /metric -->`, outlier rate `<!-- metric:clip_outlier -->0.03%<!-- /metric -->`.
- **Flux-conserving U-Net Denoiser & Anomaly Enrichment:** PSNR `<!-- metric:gen_psnr -->30.55 dB<!-- /metric -->`, SSIM `<!-- metric:gen_ssim -->0.845<!-- /metric -->`, flux error `<!-- metric:gen_flux_err -->0.249%<!-- /metric -->`. 3-signal catalog AEF@1%/5%: `<!-- metric:gen_3sig_aef1 -->4.03x<!-- /metric -->` / `<!-- metric:gen_3sig_aef5 -->2.42x<!-- /metric -->`. 2-signal live upload AEF@1%/5%: `<!-- metric:gen_2sig_aef1 -->2.25x<!-- /metric -->` / `<!-- metric:gen_2sig_aef5 -->1.10x<!-- /metric -->`.
- **3-Seed Truncated MDN (`[0, 0.45]`):** NLL `<!-- metric:mdn_nll -->-2.319<!-- /metric -->`, CRPS `<!-- metric:mdn_crps -->0.0141<!-- /metric -->`, 90% HDI coverage `<!-- metric:mdn_cov90 -->86.88%<!-- /metric -->`, sharpness `<!-- metric:mdn_sharp -->0.0759<!-- /metric -->`, bimodal fraction `<!-- metric:mdn_bimodal -->6.64%<!-- /metric -->`, PIT Wasserstein-1 `<!-- metric:mdn_pit_w1 -->0.0207<!-- /metric -->`.

### Cosmic Web GNNs (Quenching Prediction & Photometric Ablation)

| Regime | Isolated Node-MLP | Residual GraphSAGE | Residual GATv2 |
| :--- | :---: | :---: | :---: |
| Full Test (AUROC / F1) | <!-- metric:gnn_full_mlp_auc -->0.9632<!-- /metric --> / <!-- metric:gnn_full_mlp_f1 -->0.8863<!-- /metric --> | <!-- metric:gnn_full_sage_auc -->0.9636<!-- /metric --> / <!-- metric:gnn_full_sage_f1 -->0.8853<!-- /metric --> | <!-- metric:gnn_full_gat_auc -->0.9630<!-- /metric --> / <!-- metric:gnn_full_gat_f1 -->0.8850<!-- /metric --> |
| Interior Core (AUROC) | <!-- metric:gnn_core_mlp_auc -->0.9637<!-- /metric --> | <!-- metric:gnn_core_sage_auc -->0.9640<!-- /metric --> | <!-- metric:gnn_core_gat_auc -->0.9635<!-- /metric --> |
| Photometric Ablation (AUROC / F1) | <!-- metric:gnn_phot_mlp_auc -->0.9534<!-- /metric --> / <!-- metric:gnn_phot_mlp_f1 -->0.8699<!-- /metric --> | - | <!-- metric:gnn_phot_gat_auc -->0.9559<!-- /metric --> / <!-- metric:gnn_phot_gat_f1 -->0.8749<!-- /metric --> |

### ONNX Opset <!-- metric:opset_version -->18<!-- /metric --> Serving Footprint (`<!-- metric:bundle_files -->15<!-- /metric -->` files, `<!-- metric:bundle_mb -->229.18 MiB<!-- /metric -->`)

| Serving Model | Mode | Size | CPU Latency | Metric Delta |
| :--- | :---: | :---: | :---: | :---: |
| `vision_convnext_tiny` | Zero-drop FP32* | <!-- metric:ox_cn_mb -->106.30 MB<!-- /metric --> | <!-- metric:ox_cn_ms -->16.50 ms<!-- /metric --> | <!-- metric:ox_cn_delta -->0.00%<!-- /metric --> |
| `astroclip_img` | Per-channel INT8 | <!-- metric:ox_ac_mb -->22.70 MB<!-- /metric --> | <!-- metric:ox_ac_ms -->9.06 ms<!-- /metric --> | <!-- metric:ox_ac_delta -->-0.0251%<!-- /metric --> |
| `transit_resnet1d` | Dynamic INT8 | <!-- metric:ox_r1_mb -->7.67 MB<!-- /metric --> | <!-- metric:ox_r1_ms -->2.42 ms<!-- /metric --> | 0.00% |
| `redshift_mdn` | FP32 | <!-- metric:ox_md_mb -->2.39 MB<!-- /metric --> | <!-- metric:ox_md_ms -->0.36 ms<!-- /metric --> | 0.00% |
| `vae_denoiser` | FP32 | <!-- metric:ox_dn_mb -->1.99 MB<!-- /metric --> | <!-- metric:ox_dn_ms -->12.08 ms<!-- /metric --> | 0.00% |
| `transit_patchtst` | Per-channel INT8 | <!-- metric:ox_pt_mb -->1.55 MB<!-- /metric --> | <!-- metric:ox_pt_ms -->3.04 ms<!-- /metric --> | <!-- metric:ox_pt_delta -->+0.0818%<!-- /metric --> |

*\*Kept in FP32 because zero-drop FP32 ran faster on CPU (`16.50 ms` vs `22.02 ms` INT8) while keeping the full 15-file bundle at `<!-- metric:bundle_mb -->229.18 MiB<!-- /metric -->` (< 300 MiB cap).*

## Local Quickstart (Python 3.12 + Node 22+)

```bash
# 1. Verify serving artifacts and run offline + real-artifact backend tests
.venv/bin/python scripts/hydrate_artifacts.py --verify-only
.venv/bin/python scripts/audit_metrics_consistency.py --check
COSMOSIGHT_REQUIRE_REAL_ARTIFACTS=1 .venv/bin/pytest tests/ -m "not requires_torch" -v

# 2. Start pure-CPU FastAPI + DuckDB backend (port 8000)
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 3. Start dual-surface Next.js 15 frontend (port 3000)
cd frontend && npm install && npm run build && npm run start
```

Open `http://localhost:3000/` for the showcase page or jump straight to `/app/sky`, `/app/universe`, `/app/transits`, and `/app/research`.

## Cloud Deployment (Google Cloud Run + Firebase App Hosting)

Deployment is pre-configured for scale-to-zero hosting sized cleanly within a **\$10/month Google AI Pro GCP credit** (estimated **\$0 to \$2/month** for portfolio traffic). See the complete late-January launch runbook in [deploy/gcp/DEPLOY_GCP_FIREBASE.md](deploy/gcp/DEPLOY_GCP_FIREBASE.md), covering:

- [backend/Dockerfile](backend/Dockerfile) + [backend/cloudbuild.yaml](backend/cloudbuild.yaml) + [deploy/gcp/deploy_backend_cloudrun.sh](deploy/gcp/deploy_backend_cloudrun.sh) (remote Cloud Build, zero local Docker needed)
- [firebase.json](firebase.json) + [frontend/apphosting.yaml](frontend/apphosting.yaml) (Firebase App Hosting for Next.js 15)

## Deep Technical Reference

See [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md) for 30 architecture, ML physics, serving, and cloud engineering Q&As tied directly to the codebase and held-out numbers.
