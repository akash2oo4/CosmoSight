# Antigravity Prompts — Building CosmoSight (Step-by-Step)

This file contains copy-paste prompts engineered specifically to build **CosmoSight** (Project 2 — Multimodal Deep Learning Astrophysics Observatory) inside a **new Antigravity project/workspace**, enforcing genuine research-grade Deep Learning depth while staying clean on your **Colab Pro + 8 GB RAM laptop** workflow.

---

## Before You Start (2-Minute Setup in Antigravity)

1. Open `/home/akash/.gemini/antigravity/scratch/cosmosight` as your **Active Workspace** in a new Antigravity conversation (both `BUILD_SPEC.md` and `ANTIGRAVITY_PROMPTS.md` are already inside it).
2. Run **one phase per milestone** using the prompts below. Wait for each phase's **Verification Gate** to pass before moving to the next prompt.
3. For heavy streaming curation & PyTorch GPU training (**Phases 1–3**), Antigravity writes clean modular Python packages in `dl/` plus turnkey **Colab Pro** notebooks in `notebooks_colab/`. Sync `dl/` to Google Drive (or GitHub), execute on **Colab Pro (L4/A100/T4 + High-RAM)**, and download the compact exported `data_artifacts/` bundle (< 300 MB) back to your local laptop for **Phases 4–6**.
4. Tip: Use `/plan` before Phase 2, Phase 3, or Phase 5 if you want to review the detailed architectural plan first, and `/compact` whenever a long session grows heavy.

---

## Prompt 0 — Master Kickoff & Phase 0 Workspace Scaffold

> Copy and paste this as your **very first message** in the new Antigravity workspace:

```text
Read BUILD_SPEC.md completely before doing anything.

We are building **CosmoSight** — my M.Tech AI/ML flagship Deep Learning project: a Multimodal Astrophysics Observatory built on real telescope imagery, 1D optical spectra, cosmic-web graphs, and NASA exoplanet light curves, with a JWST/Rubin-grade interactive Observatory UI.

Lock in these non-negotiable engineering constraints for the entire project:
1. ZERO synthetic or toy datasets. Every model trains and evaluates strictly on real open scientific data (Hugging Face Multimodal Universe DESI/SDSS, Galaxy Zoo DESI / Galaxy10 DECals, and NASA TESS/Kepler via lightkurve).
2. ZERO sky or object leakage. Enforce disjoint HEALPix/RA sky-region splits for galaxies/spectra/graphs and strict Star-ID splits for exoplanet light curves, backed by automated unit tests.
3. FULL Modern Deep Learning mastery across all 8 pillars in BUILD_SPEC.md (ConvNeXt/Swin/ViT, 1D-ResNet/PatchTST/BiGRU, SSL MAE/SimCLR + label-efficiency curves, AstroCLIP Multimodal Alignment, Flux-Conserving Beta-VAE/Denoising U-Net + Anomaly Discovery, Normalizing Flows + MC Dropout/Ensembles, PyG GATv2 Cosmic Web GNN, and XAI + ONNX INT8 Quantization) plus Classic ML proof baselines.
4. Hardware constraint: My local laptop is Ryzen 5 5600H with 8 GB RAM and AMD RX 5500M (4 GB VRAM — DO NOT install local CUDA/ROCm PyTorch for training). I have Google Colab Pro (GPU + High-RAM) for all dataset curation and PyTorch training. Therefore:
   - Keep all PyTorch code cleanly modular inside `dl/` with turnkey Colab Pro runner notebooks in `notebooks_colab/` (using AMP BF16/FP16 + Google Drive checkpointing).
   - Export quantized ONNX models + compact DuckDB/Parquet showcase artifacts (< 300 MB) so the local FastAPI backend runs on ONNX Runtime CPU strictly under 450 MB RAM.

Start with **Phase 0 only**:
- Scaffold the complete directory structure from BUILD_SPEC.md.
- Create `pyproject.toml`, `requirements-colab.txt` (PyTorch, timm, PyG, zuko/nflows, lightkurve, datasets, lsdb, onnx, onnxruntime), `requirements-local.txt` (lightweight FastAPI, DuckDB, onnxruntime CPU, numpy, pillow — NO heavy torch required for serving), `.gitignore`, and `dl/config.py` (including real physical emission line wavelengths in Angstroms).
- Verify local Python environment imports and run an initial smoke `pytest`.
- Do NOT start Phase 1 yet; summarize what you created and confirm readiness for Phase 1.
```

---

## Prompt 1 — Phase 1: Real Multimodal Astrophysics Data Pipeline & Anti-Leakage Splits

```text
Proceed to **Phase 1 (Real Astronomical Dataset Curation & Preprocessing)** per BUILD_SPEC.md.

Build the modular data layer inside `dl/data/` and `dl/eval/`:
1. `mmu_loader.py`: Streams real cross-matched galaxy cutouts (DESI Legacy Survey multi-band `g, r, z`) paired with their 1D optical spectra (SDSS/DESI) and ground-truth spectroscopic redshift `z`, stellar mass, and `(RA, Dec)` from Hugging Face `MultimodalUniverse` / `UniverseTBD` (configurable target count: e.g., 50k galaxies for Colab Pro, 200 samples for quick dry-run).
2. `galaxyzoo_loader.py`: Loads real Galaxy Zoo DESI / Galaxy10 DECals morphology cutouts and soft/hard class labels cleanly with unified schema.
3. `tess_loader.py`: Uses `lightkurve` + NASA Exoplanet Archive TOI/KOI catalogs to fetch, clean, flatten/detrend, and construct dual-view `(global: 2001 bins, local: 201 bins)` + raw timestamped sequences for confirmed exoplanet transits, eclipsing binaries, and non-transit stars, with resumable checkpointing.
4. `transforms.py`: Domain-authentic astronomical preprocessing:
   - Lupton Asinh (arcsinh) dynamic-range flux scaling for multi-band telescope cutouts
   - Exact D4 Dihedral symmetry augmentations (8 rotations/flips) + realistic sky-background Poisson/Gaussian noise injection for denoising training
   - Spectral wavelength grid interpolation (`3800–9200 Å`) with inverse-variance masking & normalization
   - Light-curve detrending, median normalization, and missing-cadence masks
5. `splits.py` & `dl/eval/leak_audit.py` + `tests/test_sky_splits.py`:
   - Disjoint HEALPix / RA sky-region splits (70/15/15) for galaxies/spectra/graphs
   - Strict `star_id` (`TIC`/`KIC`) group splits (70/15/15) for light curves
   - Automated unit tests verifying zero sky-region overlap, zero star overlap, and valid Asinh/flux ranges.
6. `notebooks_colab/01_curate_astro_datasets.ipynb`: Turnkey Colab Pro notebook mounting Google Drive, streaming and saving curated HDF5/Parquet datasets, and printing a full class-balance, redshift-distribution, and missingness audit JSON.

Run `tests/test_sky_splits.py` and verify preprocessing on a tiny real sample (10 galaxies + 5 TESS light curves) before I execute the full curation run on Colab Pro.
```

---

## Prompt 2 — Phase 2: Classic ML Baselines + Pillars 1–3 (Vision, Exoplanet Sequence & SSL)

```text
I have completed Phase 1 dataset curation on Colab Pro. Proceed to **Phase 2 (Classic ML Proof Baselines + Deep Learning Pillars 1-3)** per BUILD_SPEC.md.

Implement modularly inside `dl/`:
1. `dl/baselines/classic_ml_baselines.py`:
   - Vision Classic ML baseline: Handcrafted CAS/color/radial-profile + HOG image descriptors → LightGBM morphology classifier.
   - Sequence Classic ML baseline: Periodogram/transit depth/duration/skewness features → LightGBM transit classifier.
   (Gives us honest, apples-to-apples proof of Deep Learning gains on the exact same test splits.)
2. **Pillar 1 (`p01_vision_backbones.py`):** PyTorch AMP (`BF16`/`FP16`) training pipeline using `timm` for **ResNet-50**, **ConvNeXt-Small**, and **Swin-Tiny / ViT-Small** with D4 symmetry augmentation, Mixup, Focal Loss, cosine LR schedule, Drive checkpointing, and 8× D4 Test-Time Augmentation (TTA). Log Macro-F1, Rare-Merger PR-AUC, ECE, and throughput.
3. **Pillar 2 (`p02_exoplanet_seq.py`):** PyTorch AMP sequence models on real NASA TESS/Kepler light curves:
   - **Dual-View 1D-ResNet** (AstroNet-style global + local branches)
   - **PatchTST / Time-Series Transformer** with continuous-time encodings & cadence padding masks (returning attention maps for UI overlays!)
   - **BiGRU + Attention** (and optional Mamba/SSM block comparison)
   Evaluate PR-AUC, ROC-AUC, and **Recall @ 1% False Positive Rate**.
4. **Pillar 3 (`p03_ssl_pretrain.py`):** Self-Supervised pretraining (**Masked Autoencoder MAE at 75% masking** and/or **SimCLR/BYOL** with astronomical rotation+PSF views) on unlabeled DESI cutouts, followed by an automated **Label-Efficiency Benchmark** (1%, 5%, 10%, 25%, 100% labels) comparing SSL-pretrained vs. Supervised-from-scratch backbones.
5. `notebooks_colab/02_train_vision_ssl_sequence.ipynb`: Clean Colab Pro notebook executing baselines + Pillars 1-3 with Drive checkpointing and saving structured metrics to `benchmarks/phase2_metrics.json`.

Write `tests/test_dl_forward_pass.py` testing forward/backward shapes and gradient flow on tiny dummy tensors locally (using lightweight CPU check or Colab dry-run syntax check) so there are zero shape bugs before I launch Colab Pro training.
```

---

## Prompt 3 — Phase 3: Pillars 4–8 (AstroCLIP, Generative/Anomaly, Normalizing Flows, GNN & ONNX Export)

```text
Proceed to **Phase 3 (Deep Learning Pillars 4-8 & ONNX Quantization Export)** per BUILD_SPEC.md.

Implement modularly inside `dl/pillars/` and `dl/eval/`:
1. **Pillar 4 (`p04_astroclip.py`):** Symmetric InfoNCE Dual-Encoder aligning **2D Galaxy Cutout Encoder** ↔ **1D Spectral Transformer** (flux + wavelength embeddings across `3800–9200 Å`) into a shared 256-D unit-hypersphere embedding space.
   - Evaluate cross-modal retrieval (**Image→Spectrum** and **Spectrum→Image** Recall@1/5/10).
   - Train a lightweight zero-shot/few-shot probe on aligned embeddings to predict spectroscopic redshift `z` and log astrophysical metrics: **$\sigma_{\text{NMAD}}$**, catastrophic outlier rate ($|\Delta z|/(1+z) > 0.15$), and $R^2$.
2. **Pillar 5 (`p05_generative_anomaly.py`):**
   - **Flux-Conserving Convolutional β-VAE** (reconstruction + KL + physical flux-conservation loss $|\sum \hat{I} - \sum I|$).
   - **Conditional Denoising U-Net** (or lightweight DDPM) recovering clean galaxy morphology from Poisson/Gaussian noisy exposures; evaluate **PSNR, SSIM, and Flux Conservation Error (%)**.
   - **Unsupervised Cosmic Anomaly Scorer** combining VAE reconstruction error + latent Mahalanobis distance + AstroCLIP Image-vs-Spectrum cosine disagreement; compute **Anomaly Enrichment Factor** on real disturbed/merging galaxies and save Top-30 weirdest real objects!
3. **Pillar 6 (`p06_flows_uncertainty.py`):**
   - **Conditional Normalizing Flow** (`zuko` or `nflows` Neural Spline Flow / MAF) conditioned on AstroCLIP embeddings to predict full non-Gaussian posterior distributions $p(z \mid x)$, capturing bimodal redshift degeneracies. Evaluate **NLL**, **PIT/SBC uniformity histogram**, and **90% Credible Interval Coverage**.
   - **MC Dropout / 3-Model Deep Ensemble** epistemic uncertainty wrapper for Vision & Transit models.
4. **Pillar 7 (`p07_cosmic_gnn.py`):** `PyTorch Geometric` spatial sky graph (`k`-NN / angular-radius neighbor graph on real RA/Dec sky patches initialized with AstroCLIP node features) comparing **Isolated Node MLP** vs. **GraphSAGE** vs. **GATv2** for predicting galaxy interaction/merger or environmental quenching, exporting learned neighbor attention weights.
5. **Pillar 8 (`p08_xai_onnx.py`):**
   - Explainability extractors: **Grad-CAM & ViT Attention Rollout** (2D cutouts), **1D Spectral Attention** (mapped against redshifted $H\alpha, [O\text{III}], H\beta, [O\text{II}]$ lines), and **Temporal Transit Attention** (1D light curves).
   - **ONNX Export + INT8 Dynamic Quantization** (`onnxruntime.quantization`) with automated parity tests (`tests/test_onnx_parity.py`) logging PyTorch FP32 vs. ONNX FP32 vs. ONNX INT8 latency, file size, RAM, and accuracy delta.
6. `notebooks_colab/03_train_astroclip_gen_flow_gnn.ipynb` and `notebooks_colab/04_export_onnx_showcase_bundle.ipynb`: Colab Pro notebooks that train Pillars 4-7, generate 3D UMAP coordinates for 3,000-5,000 held-out test galaxies, export quantized ONNX models + compact WebP cutouts + spectra + light curves + `dl_metrics.json`, and verify the total local `data_artifacts/` bundle stays **< 300 MB**.

Verify all model shapes, loss functions, and ONNX export code via unit tests before I run the Colab Pro notebooks.
```

---

## Prompt 4 — Phase 4: ONNX Runtime Inference Engine & Lightweight FastAPI Backend

```text
I have downloaded the trained `data_artifacts/` bundle from Colab Pro into `data_artifacts/`. (Inspect the real exported files & `dl_metrics.json` first—never hardcode fake metrics.)

Proceed to **Phase 4 (ONNX Runtime CPU Serving & Lightweight FastAPI Backend)** per BUILD_SPEC.md:
1. `backend/onnx_engine.py`: Pure **ONNX Runtime CPU** inference manager (zero PyTorch dependency locally!) loading quantized models lazily with LRU caching so backend RSS stays strictly **< 450 MB** on my 8 GB laptop:
   - Single-galaxy live inference (`cutout → morphology probs + MC/ensemble uncertainty + AstroCLIP embedding + denoised image + Grad-CAM/Attention heatmap + Normalizing Flow redshift posterior curve`) in **< 80 ms on CPU**.
   - Live custom light-curve inference (`flux array → transit class + PatchTST attention weights`).
2. `backend/catalog_store.py`: DuckDB + NumPy cosine-similarity search engine over the 3,000-5,000 held-out showcase galaxies (supporting instant Image→Spectrum and Spectrum→Image cross-modal retrieval in < 20 ms!).
3. `backend/routers/`:
   - `GET /api/sky/field` — compact `(id, ra, dec, z_true, z_pred, morphology, anomaly_score)` array for the interactive Sky Explorer canvas
   - `GET /api/sky/object/{obj_id}` — full multimodal packet: raw & denoised cutouts, Grad-CAM heatmap, 1D optical spectrum + spectral attention + redshifted emission-line wavelengths, Normalizing Flow $p(z \mid x)$ curve, and Cosmic Web GATv2 local neighbor subgraph
   - `POST /api/sky/infer-upload` — run live ONNX inference on a user-uploaded galaxy PNG/FITS image
   - `GET /api/universe/umap` — 3D UMAP coordinates & metadata for the Latent Universe Explorer
   - `GET /api/retrieval/{mode}/{obj_id}` — AstroCLIP cross-modal Top-K retrieval (`image-to-spectrum` or `spectrum-to-image`) + `GET /api/retrieval/anomalies` for the Top-20 Cosmic Weirdness gallery
   - `GET /api/transits` & `GET /api/transits/{star_id}` — real NASA TESS/Kepler light curves (unfolded + phase-folded), PatchTST temporal attention heatmap, and multi-model verdicts
   - `GET /api/research/benchmarks` — real Vision/Sequence/GNN ablation tables, SSL label-efficiency curves, Flow PIT/SBC calibration, AstroCLIP Recall@K & $\sigma_{\text{NMAD}}$, and ONNX FP32 vs. INT8 latency/RAM tables
4. Write `tests/test_api.py`, run `pytest`, benchmark live ONNX CPU latency (< 80 ms), and verify FastAPI RSS RAM (< 450 MB).
```

---

## Prompt 5 — Phase 5: Deep-Space Observatory UI/UX (All 4 Workspaces)

```text
Proceed to **Phase 5 (Deep-Space Observatory Mission-Control UI/UX)** per BUILD_SPEC.md.

Build the frontend inside `frontend/` using Next.js (App Router) + TypeScript + Tailwind CSS + ECharts + HTML5 Canvas / WebGL (Three.js or Plotly/ECharts-GL for the 3D Latent Universe).

Design bar — treat this like an award-winning JWST / Vera C. Rubin Science Portal, NOT a generic dark dashboard:
- **Aesthetic & Tokens:** Deep Void `#05070D`, Observatory Surface `#0B0F1A`, crisp `rgba(148,163,184,0.14)` hairline borders, Spectral Violet `#8B5CF6`, Quantum Cyan `#22D3EE`, Emission-Line Gold `#FBBF24`, Supernova Coral `#FB7185`.
- **Typography:** `Space Grotesk` for mission headers + `JetBrains Mono` with `font-variant-numeric: tabular-nums` on every RA/Dec coordinate, redshift `z`, wavelength, flux value, and probability readout.
- **Build all 4 workspaces wired cleanly to our real FastAPI + ONNX backend:**
  1. **Interactive Sky Explorer & Multimodal Galaxy Inspector:** High-DPI zoomable/pannable 2D Sky-Patch Canvas (color-mode toggle: Morphology / Redshift / Anomaly + live galaxy cutout upload), **Draggable Before/After Denoiser Slider** (Raw Noisy vs. Generative Denoised + Grad-CAM / ViT Attention toggle), **1D Optical Spectrum Chart** with spectral attention ribbon & gold markers for redshifted $H\alpha / [O\text{III}] / H\beta$ lines, **Normalizing Flow $p(z \mid x)$ Posterior Curve** with 90% HDI & true `z` marker, and **Cosmic Web GATv2 Neighborhood Mini-Graph**.
  2. **Latent Universe 3D Explorer & AstroCLIP Cross-Modal Search:** Interactive 3D UMAP Latent Universe scatter plot (smooth orbit/zoom, click any galaxy to inspect cutout + spectrum), 1-click **Image ↔ Spectrum Cross-Modal Retrieval Gallery**, and the **Cosmic Weirdness Anomaly Strip** showcasing the top unsupervised discoveries.
  3. **NASA Exoplanet Transit & Attention Lab:** Real TESS/Kepler target selector, zoomable **Photometric Light-Curve Viewer** with Unfolded ↔ Phase-Folded toggle and glowing **PatchTST Temporal Attention Heatmap** over transit dips, plus side-by-side 1D-ResNet vs. PatchTST vs. BiGRU verdicts & uncertainty.
  4. **DL Research Lab & Ablation Proof Room:** Interactive Vision / Sequence / GNN benchmark leaderboards (proving DL beats Classic ML baselines), **SSL Label-Efficiency Curve (1% → 100%)**, Normalizing Flow PIT/SBC calibration histogram, AstroCLIP True-vs-Predicted Redshift scatter ($\sigma_{\text{NMAD}}$), and **ONNX FP32 vs. INT8 Latency & Memory Card**.

Start both backend and frontend locally, open the app in the browser, visually inspect all 4 workspaces (including dragging the denoiser slider, orbiting the 3D Latent Universe, testing cross-modal search, and checking 1366x768 & 1920x1080 responsiveness), and fix any visual or console issues before finishing.
```

---

## Prompt 6 — Phase 6: Cloud Deployment, Portfolio README & Deep Learning Interview Pack

```text
Proceed to **Phase 6 (Hardening, Free Cloud Deployment & Interview Defense Pack)**:
1. Audit every chart and benchmark number in the UI against real `data_artifacts/benchmarks/dl_metrics.json` — zero hardcoded or mismatched stats.
2. Add production deployment configs so recruiters can explore CosmoSight live in 1 click:
   - `frontend/` configured for **Vercel** (`NEXT_PUBLIC_API_URL`)
   - `backend/` configured with a lightweight CPU `Dockerfile` for **Hugging Face Spaces** (free 16 GB RAM CPU tier) bundling `data_artifacts/` (< 300 MB) and running ONNX Runtime CPU cleanly.
3. Write a showcase-grade root `README.md` with:
   - Architecture Mermaid diagram, live UI screenshot slots, exact Vision/Sequence/SSL/AstroCLIP/Flow/GNN/ONNX benchmark tables, physics-grounded preprocessing notes, and 1-command local run instructions.
4. Write `docs/INTERVIEW_QA.md`: 30 hard M.Tech / Deep Learning Engineer interview questions grounded directly in *our* CosmoSight implementation (covering ConvNeXt vs. ViT inductive biases, D4 equivariance, Lupton Asinh scaling, MAE vs. SimCLR collapse prevention, InfoNCE temperature & contrastive batch-size scaling, PatchTST irregular-cadence attention, β-VAE posterior collapse & flux-conservation loss, Normalizing Flow Jacobian determinants & bimodal redshift posteriors, GATv2 dynamic attention vs. GraphSAGE, Grad-CAM limitations, and ONNX INT8 quantization calibration) with sharp answers referencing our actual metrics.
5. Run final verification (`pytest`, `npm run build`, ONNX CPU latency & backend RAM check) and summarize any remaining manual deployment steps.
```

---

## Bonus Utility Prompts (Use Anytime When Needed)

### 1. Sky-Leakage & Astronomical Preprocessing Audit
```text
Act as a hostile Astrophysics & Deep Learning peer reviewer. Audit `dl/data/splits.py`, `dl/data/transforms.py`, and all training scripts in `dl/pillars/` for subtle leakage (overlapping sky coordinates, shared TIC/KIC star IDs, normalization stats computed across test splits, target leakage in spectra/redshifts) and physics bugs (linear clipping destroying faint flux, broken wavelength masking). Report exact file & line numbers and fix them with unit tests.
```

### 2. ONNX Parity & 8 GB RAM Optimization Audit
```text
Verify numerical parity between PyTorch FP32 checkpoints and exported ONNX FP32/INT8 models in `data_artifacts/models_onnx/` across 100 real test samples. Profile live FastAPI + ONNX Runtime CPU latency and peak RSS memory during concurrent Sky Explorer, Cross-Modal Search, and custom image upload requests, keeping RSS strictly under 450 MB.
```

### 3. Observatory UI/UX Polish Pass
```text
Inspect all 4 workspaces of CosmoSight in the live browser and critique them against JWST / Vera C. Rubin Observatory visual craft. Fix any jittering numbers (enforce tabular-nums), washed-out telescope cutouts, overlapping spectral emission-line labels, sluggish 3D UMAP rotation, or cramped layouts on 1366x768 and 1920x1080 screens.
```
