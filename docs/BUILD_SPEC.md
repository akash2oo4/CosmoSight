# CosmoSight — SOTA Multimodal Deep Learning Astrophysics Observatory

> **Project Type:** M.Tech AI/ML Flagship Portfolio Project #2 (Modern Deep Learning, Computer Vision, Sequence Modeling, Self-Supervised & Multimodal Representation Learning, Generative AI, GNNs & Deep Uncertainty)
> **Domain:** Computational Astrophysics — Multi-Band Galaxy Imagery, 1D Optical Spectra, Cosmic Web Graphs & NASA Exoplanet Light Curves
> **Design Standard:** Research-grade PyTorch engineering (inspired by *AstroCLIP*, *Zoobot*, *AstroNet*, *Multimodal Universe*) + JWST / Rubin Observatory Mission-Control UI/UX

---

## 1. Project Vision & Non-Negotiable Engineering Rules

**CosmoSight** is an end-to-end **Multimodal Deep Learning Observatory** built on **100% real telescope and space-mission data** (DESI Legacy Imaging Surveys, SDSS/DESI optical spectra, Galaxy Zoo, and NASA TESS/Kepler light curves). Just as Project 1 (`PitWall OS`) proves comprehensive Classical ML mastery on tabular F1 strategy, **CosmoSight** proves comprehensive **Modern Deep Learning mastery** across Vision, Sequence, Self-Supervised, Multimodal Contrastive, Generative, Graph, and Uncertainty-Aware Neural Architectures—each solving an authentic astrophysics problem where Deep Learning decisively outperforms classical feature engineering.

### Non-Negotiable Rules
1. **Zero Synthetic / Toy Training Data:** Every model trains and evaluates strictly on real astronomical observations streamed from Hugging Face's **Multimodal Universe** (`MultimodalUniverse` / `UniverseTBD`), **Galaxy Zoo DESI / Galaxy10 DECals**, and **NASA TESS/Kepler** (`lightkurve` + NASA Exoplanet Archive).
2. **Zero Sky or Object Leakage:**
   - Galaxy imagery, spectra, and cosmic-web graphs are split strictly by **disjoint sky regions (`HEALPix` / Right Ascension bands)** so overlapping galaxy fields or duplicate observations never cross Train/Val/Test.
   - Exoplanet light curves are split strictly by **Star ID (`TIC` / `KIC`)** so multiple observation sectors of the same star never leak across splits.
3. **Domain-Authentic Astronomical Physics:**
   - Telescope cutouts use **Lupton Asinh (arcsinh) flux scaling** (preserving faint spiral arms & tidal tails across high dynamic range) instead of naive linear RGB min-max.
   - Vision models exploit **D4 Dihedral Rotational & Reflection Symmetry** (galaxies have no canonical "up" in space).
   - Sequence models handle **irregular cadence gaps** with continuous-time encodings & explicit validity masks.
4. **Hardware-Aware Compute Split (Colab Pro + 8 GB RAM Laptop):**
   - **Google Colab Pro (L4 / A100 / T4 GPU + High-RAM):** All streaming dataset curation, mixed-precision (`torch.amp` FP16/BF16) PyTorch training, SSL pretraining, AstroCLIP alignment, VAE/Diffusion, Normalizing Flows, GNN training, and ONNX FP32/INT8 export.
   - **Local Laptop (Ryzen 5 5600H, 8 GB RAM, RX 5500M):** Never run PyTorch on the local AMD GPU. Run lightweight **ONNX Runtime CPU** inference + **DuckDB/Parquet** catalog queries (< 450 MB backend RAM) + Next.js Observatory UI.
5. **Cross-Paradigm Proof:** Include Classical ML baselines (handcrafted image morphology features + LightGBM; BLS periodogram features + LightGBM) inside the benchmark suite to **quantitatively prove** why Deep Learning dominates raw perceptual and sequential scientific data.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Data["Real Open Telescope & Space Mission Data"]
        A1["Multimodal Universe (DESI Legacy Images + SDSS/DESI Spectra)"]
        A2["Galaxy Zoo DESI / Galaxy10 DECals (Morphology Labels)"]
        A3["NASA TESS & Kepler via Lightkurve (Exoplanet Light Curves)"]
    end

    subgraph Colab["Colab Pro GPU Training & Research Engine (PyTorch + AMP)"]
        B1["HEALPix Sky-Split & Asinh/Detrend Preprocessing Pipeline"]
        B2["Pillar 1-3: Vision (ConvNeXt/Swin/ViT) + SSL (MAE/SimCLR) + 1D Sequence (PatchTST/ResNet/BiGRU)"]
        B3["Pillar 4-7: AstroCLIP Multimodal + Beta-VAE/DDPM Denoiser + Normalizing Flows + Cosmic GATv2"]
        B4["Pillar 8: Grad-CAM/Attention Extractor + ONNX FP32/INT8 Quantization Export"]
    end

    subgraph Backend["Lightweight Inference Server (FastAPI + ONNX Runtime + DuckDB, <450MB RAM)"]
        C1["ONNX Runtime CPU Inference (Vision, Spectrum, Transit, Flow)"]
        C2["Vector Index (FAISS / NumPy Cosine) for Cross-Modal Retrieval"]
        C3["DuckDB Sky Catalog & Precomputed Gallery Store"]
        C4["REST API for Sky Explorer, Latent Universe & Transit Lab"]
    end

    subgraph Frontend["CosmoSight Observatory UI (Next.js + Tailwind + WebGL/Canvas + ECharts)"]
        D1["Workspace 1: Interactive Sky Explorer & Multimodal Galaxy Inspector"]
        D2["Workspace 2: 3D Latent Universe UMAP & AstroCLIP Cross-Modal Search"]
        D3["Workspace 3: NASA Exoplanet Transit & Attention Light-Curve Lab"]
        D4["Workspace 4: DL Research Lab, SSL Curves & ONNX Proof Room"]
    end

    A1 & A2 & A3 --> B1 --> B2 --> B3 --> B4
    B4 --> C1 & C2 & C3
    C1 & C2 & C3 --> C4
    C4 --> D1 & D2 & D3 & D4
```

---

## 3. Real-World Astronomical Data Pipeline & Schema

### 3.1 Datasets & Target Scale (Colab-Pro-Optimized)
| Dataset | Source | Target Curated Size | Real Physical Signals & Ground Truth |
| :--- | :--- | :--- | :--- |
| **Cross-Matched Galaxies (Images + 1D Spectra)** | Hugging Face `MultimodalUniverse` / `UniverseTBD` (DESI Legacy Survey + SDSS/DESI via `datasets` / `lsdb`) | **50,000–80,000 galaxies** (~4–8 GB streaming cache on Colab) | Multi-band `(g, r, z)` float cutouts (`128×128`), 1D optical spectra (flux & inverse-variance over `3800–9200 Å`), ground-truth spectroscopic **redshift `z`**, stellar mass $\log M_*$, RA/Dec coordinates. |
| **Galaxy Morphology Catalog** | Galaxy Zoo DESI / `Galaxy10 DECals` (Hugging Face / Zenodo) | **17,736–50,000 labeled galaxies** | 10-class morphology labels & volunteer vote fractions (Disturbed, Merging, Round Smooth, Barred Spiral, Tight/Loose Spiral, Edge-on with/without bulge). |
| **Exoplanet & Stellar Light Curves** | NASA TESS & Kepler via `lightkurve` + NASA Exoplanet Archive (TOI/KOI tables) | **6,000–12,000 light curves** (balanced across confirmed planets, eclipsing binaries, non-transits) | Raw & flattened photometric flux time series (`global view: 2001 bins`, `local transit view: 201 bins`), orbital period, transit duration, planet radius ratio. |

### 3.2 Split Strategy (Zero Sky / Object Leakage)
- **Galaxies (Images + Spectra + GNN):** Partition by `HEALPix` sky pixels (or RA bands): **70% Train / 15% Val / 15% Locked Test** across spatially disjoint sky footprints.
- **Exoplanet Light Curves:** `GroupShuffleSplit` strictly by `star_id` (`TIC_ID` / `KIC_ID`): **70% Train / 15% Val / 15% Locked Test**.

### 3.3 Compact Local Showcase Bundle (`data_artifacts/`, Target < 300 MB)
Colab Pro trains on the full tens-of-thousands dataset, then exports a compact local artifact pack for your 8 GB laptop & cloud demo:
- `models_onnx/`: Quantized ONNX models (`vision_convnext_int8.onnx`, `astroclip_img_int8.onnx`, `astroclip_spec_fp32.onnx`, `transit_patchtst_int8.onnx`, `vae_denoiser_fp32.onnx`, `redshift_flow_fp32.onnx`).
- `catalog/sky_showcase.parquet`: **3,000–5,000 real held-out test galaxies** with RA/Dec, true redshift `z`, predicted morphology, Normalizing Flow posterior summaries, AstroCLIP 128-D embeddings, 3D UMAP coordinates, anomaly scores, and GNN neighborhood edges.
- `catalog/cutouts_webp/` & `spectra_npz/`: Compact visual cutouts + downsampled denoised reconstructions + 1D optical spectra for the showcase sky patch.
- `catalog/lightcurves_showcase.parquet`: **200–300 real held-out TESS/Kepler light curves** (confirmed exoplanets, eclipsing binaries, false positives) with pre-aligned attention weights & live ONNX inference support.
- `benchmarks/dl_metrics.json`: Exact evaluation metrics across every pillar, SSL label-efficiency curves, ablation tables, and ONNX latency/memory benchmarks.

---

## 4. The 8 Deep Learning Pillars (Complete Architecture & Research Spec)

Every pillar is implemented as clean, modular PyTorch (`torch`, `timm`, `torch_geometric`, `zuko`/`nflows`, `einops`) code under `dl/pillars/` with mixed-precision training, cosine LR schedules, gradient clipping, and deterministic seeds.

### Pillar 1 — Modern Vision Backbones (CNN vs. Hierarchical ViT + Physics Symmetry)
- **Architectures:**
  - **ConvNeXt-Small** (modern depthwise-separable ConvNet)
  - **Swin-Tiny / ViT-Small** (shifted-window / patch Vision Transformer)
  - **ResNet-50** (classic CNN reference)
  - **Baseline Proof:** Handcrafted astronomical image moments (concentration, asymmetry, smoothness, color ratios, HOG) + **LightGBM** to prove Deep Learning beats feature engineering on raw galaxy imagery.
- **Training Rigor:** Lupton Asinh multi-band preprocessing, **D4 dihedral augmentation** (all 8 rotation/flip symmetries) + Test-Time Augmentation (TTA), **Focal Loss + Mixup** (handling rare galaxy mergers).
- **Astrophysics Job:** 10-class Galaxy Morphology classification & rare merger detection.
- **Metrics:** Macro-F1, Rare-Merger PR-AUC, Top-1 Accuracy, ECE calibration, Inference Throughput.

### Pillar 2 — 1D Sequence & Time-Series Deep Learning (Exoplanet Transit Engine)
- **Architectures:**
  - **Dual-View 1D-ResNet** (AstroNet-style global + local folded light-curve branches)
  - **PatchTST / Time-Series Transformer** with continuous-time positional encodings & missing-cadence attention masking
  - **BiGRU + Attention** (and optional **Mamba / Selective SSM** block comparison if supported cleanly on Colab GPU)
  - **Baseline Proof:** Classical Box Least Squares (BLS) periodogram summary features + **LightGBM**.
- **Astrophysics Job:** Classify real NASA TESS/Kepler light curves into **Confirmed Exoplanet Transit**, **Eclipsing Binary**, or **Stellar Variability / Non-Transit**.
- **Metrics:** **PR-AUC**, **Recall @ 1% False Positive Rate** (standard NASA transit vetting metric!), ROC-AUC, F1.

### Pillar 3 — Self-Supervised Representation Learning (SSL Pretraining & Label Efficiency)
- **Architectures:** **Masked Autoencoder (MAE — 75% patch masking)** *and/or* **SimCLR / BYOL Contrastive SSL** using **rotational/flip + PSF-noise astrophysical views** as domain-authentic positive pairs on unlabeled DESI Legacy Survey galaxy cutouts.
- **Astrophysics Job:** Learn general-purpose physical galaxy representations without manual labels, then benchmark **Linear Probing & Fine-Tuning across 1%, 5%, 10%, 25%, and 100% labeled subsets** against Supervised-from-Scratch ViT/ConvNeXt.
- **Metrics:** Label-Efficiency Curve (Macro-F1 vs. % labels), Linear Probe Accuracy, kNN retrieval accuracy in SSL latent space.

### Pillar 4 — Multimodal Contrastive Foundation Model (*AstroCLIP*-Style Image ↔ Spectrum Alignment)
- **Architectures:** Symmetric **CLIP / InfoNCE Dual-Encoder** with learnable temperature $\tau$:
  - **Image Tower:** Pretrained ViT/ConvNeXt backbone → 256-D normalized projection head.
  - **1D Spectrum Tower:** Multi-scale 1D-Conv Stem + **Spectral Transformer** (processing optical flux & wavelength tokens across `3800–9200 Å`) → 256-D normalized projection head.
  $$\mathcal{L}_{\text{AstroCLIP}} = \frac{1}{2}\Big(\text{CE}(\mathbf{Z}_{\text{img}}\mathbf{Z}_{\text{spec}}^T / \tau,\ \mathbf{I}) + \text{CE}(\mathbf{Z}_{\text{spec}}\mathbf{Z}_{\text{img}}^T / \tau,\ \mathbf{I})\Big)$$
- **Astrophysics Job:**
  1. **Cross-Modal Retrieval:** Retrieve the matching optical spectrum from an image alone (and vice versa) across the held-out sky patch.
  2. **Zero-Shot / Few-Shot Photometric Redshift (`z`) & Stellar Mass Estimation** directly from aligned embeddings.
- **Metrics:** Cross-modal **Recall@1, Recall@5, Recall@10** (both Image→Spectrum & Spectrum→Image); Redshift **$\sigma_{\text{NMAD}}$** ($1.48 \times \text{median}(|\Delta z|/(1+z))$), **Catastrophic Outlier Fraction** ($|\Delta z|/(1+z) > 0.15$), and $R^2$.

### Pillar 5 — Generative Deep Learning (Telescope Denoising & Unsupervised Cosmic Anomaly Discovery)
- **Architectures:**
  - **Convolutional β-VAE** (clean continuous latent space + fast reconstruction) with a **Physics Flux-Conservation Loss Term** ($\lambda_{\text{flux}} \cdot |\sum \hat{I} - \sum I|$ so reconstructed galaxies conserve total luminosity!).
  - **Conditional Denoising U-Net / Lightweight DDPM** trained by adding realistic Poisson sky-background & Gaussian readout noise to clean high-SNR DESI galaxies to learn blind telescope denoising/deblending.
- **Astrophysics Job:**
  1. **Telescope Image Denoising:** Recover faint spiral structure from noisy exposures.
  2. **Unsupervised Cosmic Anomaly Scoring:** Combine **VAE Reconstruction Error + Latent Mahalanobis Distance + AstroCLIP Image-vs-Spectrum Cosine Disagreement** to automatically surface the weirdest objects in the test sky (ring galaxies, tidal mergers, overlapping blends, strong lens candidates!).
- **Metrics:** **PSNR (dB)**, **SSIM**, **Flux Conservation Error (%)**, and **Anomaly Enrichment Factor** (fraction of true disturbed/merging galaxies in the Top-1% highest anomaly scores vs. random baseline!).

### Pillar 6 — Deep Uncertainty Quantification & Normalizing Flows (Simulation-Based Inference)
- **Architectures:**
  - **Conditional Normalizing Flow** (Neural Spline Flow / Masked Autoregressive Flow via `zuko` or `nflows`) conditioned on Pillar 4's AstroCLIP embedding to model full non-Gaussian posterior densities $p(z \mid \mathbf{e}_{\text{img}})$ (naturally capturing **bimodal redshift degeneracies**!).
  - **MC Dropout + 3-Model Deep Ensemble** on Vision/Sequence heads separating epistemic vs. aleatoric uncertainty.
- **Astrophysics Job:** Provide mathematically valid error bars and bimodal posterior distributions for galaxy redshift `z` and exoplanet transit confidence.
- **Metrics:** **Negative Log-Likelihood (NLL)**, **Probability Integral Transform (PIT) / Simulation-Based Calibration (SBC)** uniformity, **90% Credible Interval Empirical Coverage**, and Sharpness.

### Pillar 7 — Graph Neural Networks (Cosmic Web Environment Modeling)
- **Architectures:** **GATv2 (Graph Attention Network v2)** vs. **GraphSAGE** (`PyTorch Geometric`) on spatial sky graphs where nodes = galaxies in a real sky patch (node features = AstroCLIP embeddings + apparent magnitude) and edges = angular/3D neighbor proximity within cosmic groups & filaments ($k$-NN radius graph).
- **Astrophysics Job:** Predict **galaxy merger/interaction probability or red-sequence environmental quenching** using neighborhood structure—proving quantitatively whether **GATv2 + neighbor context** improves over isolated single-galaxy MLPs!
- **Metrics:** AUROC, PR-AUC, F1 improvement over isolated node-only MLP baseline, learned edge attention weight inspection.

### Pillar 8 — Deep Explainability & Production ONNX Quantization
- **Visual & Scientific Interpretability:**
  - **ViT Attention Rollout & Grad-CAM** on 2D galaxy cutouts (highlighting galactic bars, spiral arms, merger bridges).
  - **1D Spectral Attention Overlays** highlighting real physical atomic emission/absorption lines (**$H\alpha\ 6563\text{\AA}$, $[O\text{III}]\ 5007\text{\AA}$, $H\beta\ 4861\text{\AA}$, $[O\text{II}]\ 3727\text{\AA}$, $4000\text{\AA}$ Balmer break** shifted by $(1+z)$!).
  - **Temporal Attention Heatmaps** over NASA TESS light curves pinpointing the exact exoplanet transit dips.
- **Inference Optimization (For 8 GB RAM Laptop & Free Cloud):**
  - Export trained PyTorch models to **ONNX** + apply **INT8 Dynamic Quantization** (`onnxruntime.quantization`).
  - Publish exact **Latency (ms), Memory (MB), Model Size (MB), and Accuracy Delta** comparing PyTorch FP32 vs. ONNX FP32 vs. ONNX INT8.

---

## 5. Super Visual UI/UX Specification (Deep-Space Observatory Mission Control)

### 5.1 Visual Language & Design System
- **Theme:** Futuristic Deep-Space Telescope Portal — inspired by JWST MAST, Vera C. Rubin Sky Viewer, and ESA Gaia Mission Control.
- **Color Tokens:**
  - Deep Void Canvas: `#05070D`
  - Observatory Panel Surface: `#0B0F1A` with crisp `1px solid rgba(148, 163, 184, 0.14)` hairline borders
  - Starlight Primary Text: `#F1F5F9` | Muted Telemetry Text: `#8B9BB4`
  - Spectral Violet: `#8B5CF6` (AstroCLIP / latent universe accents)
  - Quantum Cyan: `#22D3EE` (Normalizing Flow posteriors, transit attention, focus states)
  - Emission-Line Gold: `#FBBF24` (physical spectral markers $H\alpha / O[\text{III}]$)
  - Supernova Coral: `#FB7185` (cosmic anomalies, rare mergers, high epistemic uncertainty alerts)
- **Typography:**
  - Display / Mission Headers: `Space Grotesk` (geometric, refined scientific authority, clean uppercase micro-labels).
  - All Scientific Readouts (RA/Dec, Redshift `z`, Wavelength $\text{\AA}$, Flux, Confidence): `JetBrains Mono` with **`font-variant-numeric: tabular-nums`**.

### 5.2 Four Core Workspaces

#### Workspace 1: **Interactive Sky Explorer & Multimodal Galaxy Inspector** *(Hero Screen)*
- **Left Panel — Interactive Sky-Patch Field (High-DPI Canvas):** Plots 3,000+ real held-out test galaxies at their true celestial `(RA, Dec)` coordinates, color-coded by toggle (`Morphology` / `Redshift z` / `Cosmic Anomaly Score`). Zoom, pan, click any celestial object—or **upload your own galaxy PNG/FITS image** for live ONNX inference!
- **Center Hero — Split Telescope Cutout & Spectrum Inspector:**
  - **Interactive Before/After Slider:** Drag across the galaxy cutout to compare *Raw Noisy Telescope Exposure* ↔ *Generative Denoised Reconstruction*, plus a 1-click **Grad-CAM / ViT Attention Rollout** toggle.
  - **1D Optical Spectrum Panel (ECharts):** Real flux-vs-wavelength trace with glowing **Spectral Transformer Attention Ribbon** and vertical gold markers at redshifted emission lines ($H\alpha$, $O[\text{III}]$, $H\beta$, Balmer break).
- **Right Panel — Astrophysics AI Readout:**
  - Morphology probability bars + MC Dropout uncertainty bar.
  - **Normalizing Flow Posterior Density Chart $p(z \mid x)$:** Smooth full probability curve showing 90% credible interval & true spectroscopic `z` vertical line (highlighting bimodal degeneracies when present!).
  - **Cosmic Web GNN Mini-Graph:** Shows the selected galaxy's local sky neighbors & GATv2 attention edge weights.

#### Workspace 2: **Latent Universe 3D Explorer & AstroCLIP Cross-Modal Search**
- **Center Hero — Interactive 3D/2D WebGL UMAP Latent Universe:** Explore thousands of galaxies organized purely by AstroCLIP physics embeddings (smooth transitions from red ellipticals → blue spirals → chaotic mergers!). Click any glowing node to inspect its cutout + spectrum instantly.
- **Cross-Modal Retrieval Bar:** Click **"Search by Image → Retrieve Matching Spectra"** or **"Search by Spectrum → Retrieve Matching Galaxies"** to display Top-8 cosine-similarity matches from the real held-out catalog.
- **"Cosmic Weirdness" Discovery Strip:** Curated carousel of the Top-20 most anomalous real objects discovered automatically by VAE + AstroCLIP disagreement (tidal mergers, rings, lenses) with visual explanations.

#### Workspace 3: **NASA Exoplanet Transit & Attention Lab**
- **Star Catalog Selector:** Pick from real held-out NASA TESS/Kepler targets (`Confirmed Exoplanets`, `Eclipsing Binaries`, `False Positives / Variable Stars`) or upload a custom CSV light curve.
- **Interactive Photometric Light-Curve Viewer (ECharts):** Switch smoothly between **Full Unfolded Light Curve** and **Phase-Folded Transit Zoom**, overlaid with a glowing **PatchTST Temporal Attention Heatmap** illuminating the exact U-shaped planet transit dips.
- **Multi-Architecture Verdict Card:** Live ONNX predictions + epistemic uncertainty comparing `Dual-View 1D-ResNet` vs. `PatchTST Transformer` vs. `BiGRU`.

#### Workspace 4: **DL Research Lab & Ablation Proof Room** *(Designed for Technical Interviews)*
- **Cross-Paradigm & Architecture Leaderboards:**
  - *Vision Table:* Classic ML (HOG/Moments + LightGBM) vs. ResNet-50 vs. ConvNeXt-Small vs. Swin/ViT vs. **SSL-Pretrained ViT**.
  - *Sequence Table:* Classic ML (BLS + LightGBM) vs. 1D-ResNet vs. BiGRU vs. **PatchTST Transformer**.
  - *GNN Table:* Isolated Node MLP vs. GraphSAGE vs. **GATv2 Cosmic Web**.
- **SSL Label-Efficiency Curve:** Interactive line chart comparing Supervised-from-Scratch vs. MAE/SimCLR Self-Supervised pretraining across 1% → 100% labels.
- **Uncertainty & AstroCLIP Audit:** Normalizing Flow PIT/SBC uniformity histogram + AstroCLIP Cross-Modal Recall@K & Redshift $\sigma_{\text{NMAD}}$ scatter plot (True $z$ vs. Predicted $z$).
- **ONNX Quantization Benchmark Card:** Side-by-side latency (ms), model size (MB), RAM, and Macro-F1 retention across PyTorch FP32 → ONNX FP32 → ONNX INT8.

---

## 6. Repository Structure

```text
cosmosight/
├── BUILD_SPEC.md                       # This master specification
├── ANTIGRAVITY_PROMPTS.md              # Phased execution prompts for Antigravity
├── README.md                           # Portfolio showcase + real benchmarks + screenshots
├── docs/
│   └── INTERVIEW_QA.md                 # Deep Learning math & architecture defense guide
├── notebooks_colab/                    # Designed for Google Colab Pro (L4/A100 GPU + High-RAM)
│   ├── 01_curate_astro_datasets.ipynb
│   ├── 02_train_vision_ssl_sequence.ipynb
│   ├── 03_train_astroclip_gen_flow_gnn.ipynb
│   └── 04_export_onnx_showcase_bundle.ipynb
├── dl/                                 # Clean, modular PyTorch Deep Learning library
│   ├── config.py                       # Sky splits, seeds, physical constants, emission lines
│   ├── data/
│   │   ├── mmu_loader.py               # Hugging Face Multimodal Universe / LSDB streaming
│   │   ├── galaxyzoo_loader.py         # Galaxy Zoo DESI / Galaxy10 DECals loader
│   │   ├── tess_loader.py              # NASA TESS/Kepler Lightkurve downloader & detrender
│   │   ├── transforms.py               # Lupton Asinh stretch, D4 equivariance, noise injection
│   │   └── splits.py                   # HEALPix sky-region & Star-ID anti-leakage splits
│   ├── baselines/
│   │   └── classic_ml_baselines.py     # HOG/Moments+LGBM & BLS+LGBM proof baselines
│   ├── pillars/
│   │   ├── p01_vision_backbones.py     # ResNet-50, ConvNeXt-Small, Swin/ViT + Focal/TTA
│   │   ├── p02_exoplanet_seq.py        # Dual-View 1D-ResNet, PatchTST, BiGRU/SSM
│   │   ├── p03_ssl_pretrain.py         # MAE / SimCLR astrophysical SSL + label-efficiency eval
│   │   ├── p04_astroclip.py            # Image <-> 1D Spectrum InfoNCE Multimodal Alignment
│   │   ├── p05_generative_anomaly.py   # Flux-conserving Beta-VAE + Conditional Denoising U-Net
│   │   ├── p06_flows_uncertainty.py    # Conditional Normalizing Flows (SBI) + MC Dropout/Ensembles
│   │   ├── p07_cosmic_gnn.py           # PyG GATv2 & GraphSAGE cosmic web neighborhood graph
│   │   └── p08_xai_onnx.py             # Grad-CAM, Attention Rollout, Spectral/Temporal Attn + ONNX INT8
│   └── eval/
│       ├── astro_metrics.py            # sigma_NMAD, outlier rate, Recall@1%FPR, SBC/PIT, SSIM, Flux Err
│       └── leak_audit.py               # Automated sky-overlap & Star-ID leakage checks
├── data_artifacts/                     # Compact exported Colab bundle (<300 MB)
│   ├── models_onnx/
│   ├── catalog/
│   └── benchmarks/
├── backend/                            # Lightweight FastAPI + ONNX Runtime + DuckDB (<450MB RAM)
│   ├── main.py
│   ├── onnx_engine.py
│   ├── catalog_store.py
│   └── routers/
│       ├── sky.py
│       ├── retrieval.py
│       ├── transits.py
│       └── research.py
├── frontend/                           # Next.js (App Router) + TypeScript + Tailwind
│   ├── src/
│   │   ├── app/
│   │   ├── components/
│   │   │   ├── sky/                    # SkyFieldCanvas, DenoiseSlider, SpectrumAttnChart, FlowPosterior
│   │   │   ├── universe/               # LatentUniverse3D, CrossModalSearch, AnomalyGallery
│   │   │   ├── transits/               # LightCurveAttnChart, PhaseFoldToggle, ModelVerdictCard
│   │   │   └── research/               # AblationTables, SSLEfficiencyChart, ONNXBenchmarkCard
│   │   └── lib/api.ts
│   └── package.json
└── tests/
    ├── test_sky_splits.py
    ├── test_dl_forward_pass.py
    ├── test_onnx_parity.py
    └── test_api.py
```

---

## 7. Phased Build Roadmap & Verification Gates

| Phase | Deliverable | Environment | Hard Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Monorepo scaffold, `requirements-colab.txt` & `requirements-local.txt`, `dl/config.py` | Local Laptop | `pytest` runs clean; DuckDB/ONNX Runtime & FastAPI imports verified |
| **Phase 1** | Real dataset streaming (`MultimodalUniverse`, `Galaxy10/GZ`, `lightkurve`) + HEALPix/Star-ID split + Asinh transforms | Colab Pro | Zero sky/star overlap tests pass; curated Parquet/HDF5 cache + data audit JSON generated |
| **Phase 2** | Classic ML baselines + Pillars 1–3 (ConvNeXt/Swin/ViT, MAE/SimCLR SSL + label-efficiency curve, 1D-ResNet/PatchTST/BiGRU) | Colab Pro GPU | DL vision beats HOG+LGBM by wide margin; SSL beats scratch at 1–10% labels; PatchTST/1D-ResNet Recall@1%FPR verified |
| **Phase 3** | Pillars 4–8 (AstroCLIP, Flux-Conserving VAE/Denoiser + Anomaly Discovery, Normalizing Flows, Cosmic GATv2, XAI + ONNX INT8 export) | Colab Pro GPU | AstroCLIP Recall@10 strong; Redshift $\sigma_{\text{NMAD}}$ & 90% Flow coverage validated; ONNX parity check (< 0.5% accuracy drop); exported bundle < 300 MB |
| **Phase 4** | FastAPI + ONNX Runtime CPU inference + Vector Cross-Modal Retrieval + DuckDB Catalog | Local Laptop | Live single-galaxy ONNX inference < 80 ms on CPU; all `pytest` API tests pass; backend RSS RAM < 450 MB |
| **Phase 5** | Deep-Space Observatory UI (all 4 workspaces + Sky Canvas + 3D Latent Universe + Denoiser Slider + Transit Attention) | Local Laptop | Browser visual QA passes across all 4 screens; custom cutout upload works live; 60fps canvas interaction; zero console errors |
| **Phase 6** | Vercel + HF Spaces deployment, showcase `README.md`, Deep Learning `INTERVIEW_QA.md` | Local + Cloud | Public live observatory URL verified; every metric matches real `dl_metrics.json` |

---

## 8. Compute & Memory Discipline (Colab Pro + 8 GB RAM Laptop Guide)
- Use `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` (on A100/L4) or `float16` (on T4) + `DataLoader(num_workers=2, pin_memory=True)` on Colab Pro so every training run finishes fast without burning unnecessary compute units.
- Save checkpoints to Google Drive after every epoch so Colab disconnects never lose training progress.
- Locally, **never install full CUDA PyTorch** inside the serving venv—use `onnxruntime` CPU + `numpy` + `duckdb` + `pillow` so your 8 GB RAM laptop stays cool, snappy, and well under 450 MB backend memory.
