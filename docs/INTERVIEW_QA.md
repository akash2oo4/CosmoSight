# CosmoSight — 30 Technical Interview Questions & Defense Guide

Every answer below maps directly to verified files in this repository and real held-out evaluation numbers recorded in [dl_metrics.json](../data_artifacts/benchmarks/dl_metrics.json).

---

## 1. Data Curation, Zero-Leakage Splits & Astrophysics Physics

### Q1. Why did you split galaxies on contiguous HEALPix tiles instead of random shuffling?
Random train/val/test splits leak spatially adjacent galaxies, shared sky background systematics, dust extinction gradients, and cosmic-web graph edges across splits. In `dl/data/mmu_loader.py` and `dl/data/galaxyzoo_loader.py`, CosmoSight partitions 20 contiguous Order-4 HEALPix tiles (`Nside = 16`) with a polygon-vertex guard-band (`min_boundary_gap_deg = 3.6889 deg`) and drops border galaxies (`321` dropped from Galaxy10 DECaLS), guaranteeing `sky_leakage_overlap_count = 0` in `dl_metrics.json`.

### Q2. How do you prevent data leakage in the NASA TESS exoplanet dataset?
Multiple sectors or epochs from the same star share host-star rotation, stellar flares, and instrumental systematics. `dl/data/tess_loader.py` groups strictly by unique star identifier (`TIC`), yielding `6,280 / 1,347 / 1,345` light curves across `6,427` unique stars with `star_leakage_overlap_count = 0`.

### Q3. Why avoid calling `lightkurve` 6,000+ times for training data?
Looping MAST HTTP requests per target takes hours, triggers rate limiting, and hurts reproducibility. Instead, `tess_loader.py` downloads a bulk version-pinned Hugging Face real TESS 200-second FFI dataset (`nyu-planet-finders/tess-ffi-200s-train`) cross-matched against cached NASA TAP tables (`toi`, `pscomppars` -> `10,994` TIC entries), running in `~331 s` with `--fast-numpy-bls`.

### Q4. Why apply Lupton asinh RGB scaling instead of linear min-max stretching?
Astronomical surface brightness spans several orders of magnitude between bright elliptical cores and faint tidal tails or spiral arms. Linear scaling crushes faint arms to zero; `preprocess_config.json` locks Lupton asinh (`Q = 8.0`, `alpha = 1.5`, band weights `z=1.5, r=3.4, g=6.0`) plus shared training-set `(channel_mean, channel_std)` across both PyTorch training (`dl/`) and pure-NumPy serving (`backend/preprocessing.py`).

### Q5. Why write a custom pure-Python FITS 4.0 reader instead of importing `astropy` in the backend?
`astropy` pulls large transitive dependencies (`scipy`, C extensions) that bloat container size and cold-start RSS. [backend/fits_reader.py](../backend/fits_reader.py) handles bounded `.fits.gz` decompression (`<= 5 MiB`), 2880-byte HDU header/data skipping (empty primary + `BINTABLE`/heap extensions), `ZIMAGE=T` 422 rejection, pre-allocation pixel-bomb checks (`<= 16,777,216` pixels -> `413`), `BLANK` masking, `BSCALE/BZERO` float64 scaling, and 4-band DR10 (`[0, 1, 3]`) slicing with zero external dependencies beyond NumPy.

---

## 2. Computer Vision, Self-Supervised AstroMAE & Forward-Only XAI

### Q6. Why train both ConvNeXt-Small and ConvNeXt-Tiny?
ConvNeXt-Small (`49.48M` params) anchors the accuracy leaderboard (`Macro-F1 = 0.8624`, `Top-1 = 0.8860`, `ECE = 0.0251`). ConvNeXt-Tiny (`27.84M` params) trails by only `0.0024` Macro-F1 (`0.8600`, and actually slightly higher rare-merger PR-AUC `0.8832` vs `0.8779`) while cutting CPU inference latency and memory substantially for serving.

### Q7. How much did deep learning beat a domain-engineered classical ML baseline on morphology?
Our classical baseline extracts 350-D morphological features (CAS, Gini, M20, radial profiles, HOG) into LightGBM (`dl/baselines/classic_ml_baselines.py`) and reaches `Macro-F1 = 0.6839` (`Merger PR-AUC = 0.7450`). ConvNeXt-Tiny lifts Macro-F1 by **+17.6 pts** (`0.8600`) and rare-merger PR-AUC by **+13.8 pts** (`0.8832`).

### Q8. How does Forward-Only CAM work in ONNX Runtime CPU with zero autograd?
Traditional Grad-CAM requires a backward pass through the model, which ONNX Runtime CPU does not expose. `dl/pillars/p01_vision_backbones.py` exports `(logits, ensemble_logits, feature_map, classifier_weights)` directly from `forward()`. In [backend/preprocessing.py](../backend/preprocessing.py), `compute_forward_cam()` multiplies the `768`-channel `4x4` final feature map by the winning class's classifier weight vector in pure NumPy, applies ReLU, and upsamples to `16x16` (`max_abs_diff = 4.17e-7` vs PyTorch Grad-CAM).

### Q9. What physically grounded augmentations and calibration steps were used for galaxy vision?
Because galaxies lack a canonical "up" direction, `p01_vision_backbones.py` uses D4 dihedral symmetry augmentations (8 exact rotations/flips without interpolation blur), Mixup, Focal Loss for imbalanced rare mergers, and 8x D4 test-time augmentation. Post-training validation temperature scaling (`val_temperature = 0.6417` for ConvNeXt-Tiny) is baked directly inside the exported ONNX graph so served probabilities stay calibrated (`ECE = 0.0301`).

### Q10. Did AstroMAE self-supervised pretraining genuinely pay off on held-out Galaxy10?
Yes. In `dl/pillars/p03_ssl_pretrain.py` (75% patch masking on unnormalized Lupton-RGB), MAE-pretrained ViT-Small beats scratch ViT-Small across every label budget: at **10% labels**, Macro-F1 jumps from `0.4483` to `0.6211` (**+17.3 pts**); at **100% labels**, `0.7807` vs `0.7337` (**+4.7 pts**); frozen linear `kNN-20` reaches `0.5743` without fine-tuning.

---

## 3. Exoplanet Time Series, Label-Blind BLS & Cadence Gaps

### Q11. Why did BLS + LightGBM beat PatchTST on Recall@1%FPR? That sounds counterintuitive.
It is an honest, realistic scientific result. Hand-engineered transit/BLS/FFT features fed into LightGBM excel at sharp boxcar depth/SNR thresholding in low-FPR regimes (`Recall@1%FPR = 0.1101`, `PR-AUC = 0.5789`). Meanwhile, Dual-View 1D-ResNet achieved the highest `ROC-AUC` (`0.8179` vs `0.8069`), and PatchTST (`1.41M` params, `PR-AUC = 0.5708`, `Recall@1%FPR = 0.0948`) provides interpretable patch-level temporal attention overlays directly over transit ingresses/egresses without hand-crafted features. Reporting the classical baseline honestly instead of weakening it builds credibility.

### Q12. How do you handle real NASA TESS sector cadence gaps in both training and visualization?
Real TESS light curves contain multi-day downlink gaps. In `dl/pillars/p02_exoplanet_seq.py`, PatchTST receives an explicit binary validity mask alongside flux so attention skips empty cadences. On the frontend, [LightCurveAttnChart.tsx](../frontend/src/components/transits/LightCurveAttnChart.tsx) converts `valid_mask === 0` entries to `null` with `connectNulls: false` so gaps display truthfully as breaks rather than interpolated lines.

### Q13. How does live CSV upload handle light curves without a known orbital period?
When a user omits `period_days` in `POST /api/transits/infer-upload`, [backend/preprocessing.py](../backend/preprocessing.py) runs a vectorized pure-NumPy coarse-to-fine **label-blind Box-Least-Squares (BLS)** periodogram (zero `astropy`, `< 10 ms`). If the time span is `< 1.5 days` or lacks a significant peak, it falls back cleanly with `phase_folded: false` and an explicit UI warning rather than guessing a bogus fold.

### Q14. Why does live CSV upload only show 2 verdicts plus a muted third column?
The serving container holds `transit_patchtst_int8.onnx` and `transit_resnet1d_fp32.onnx` (`2.42 ms` / `3.04 ms`). Shipping the full offline 42-D Astropy/LightGBM feature extractor would pull `scipy`/`lightgbm` into production. For catalog stars, all 3 predictions are precomputed in `lightcurves_showcase.parquet`; for custom CSVs, [ModelVerdictCard.tsx](../frontend/src/components/transits/ModelVerdictCard.tsx) transparently renders `"Catalog baseline only (offline LightGBM)"`.

### Q15. How do the 3-head epistemic classifiers compare to MC Dropout?
In `dl_metrics.json` (`uncertainty_mdn.epistemic_audit`), for ConvNeXt-Tiny, `ensemble_3head` improves NLL (`0.4584` vs `0.4632` single-head / `0.4624` MC-Dropout-16) and Brier score (`0.2150` vs `0.2154`) in **one single deterministic forward pass**, avoiding 16x CPU latency overhead during live uploads.

---

## 4. AstroCLIP, Generative Denoising, Anomaly Scoring & 3-Seed Truncated MDN

### Q16. How is AstroCLIP aligned and evaluated?
`dl/pillars/p04_astroclip.py` pairs an MAE-initialized ViT-Small image tower (`22.14M` params) with a 1,024-bin log-wavelength 1D Spectral Transformer (`3.11M` params) projecting into a shared 256-D hypersphere trained with symmetric FP32 InfoNCE (`logit_scale <= ln(100)`). Across `8,581` held-out test pairs, it achieves `I2S R@10 = 17.25%` (`MedR = 58.0`), `S2I R@10 = 17.89%` (`MedR = 61.0`), and frozen-embedding redshift `sigma_NMAD = 0.0193` (`R^2 = 0.8586`, catastrophic outlier rate `0.03%`).

### Q17. Why keep the denoiser U-Net tiny (`0.52M` params) and skip `torch.median`?
The offline `Flux-Conserving beta-VAE` (`3.64M`) handles deep reconstruction analysis, while serving uses a slim conditional U-Net (`[16, 32, 64, 128]`, `0.52M` params, `1.99 MB`) trained with Charbonnier L1 + pure-PyTorch `11x11` Gaussian SSIM + `0.25` total-flux penalty (`PSNR = 30.55 dB`, `SSIM = 0.845`, flux conservation error `0.249%`). Replacing `torch.median` with the analytical Gaussian MAD estimator `1.2533 * mean(|border - mean(border)|)` keeps the graph 100% ONNX opset 18 native.

### Q18. How does unsupervised anomaly scoring work when an uploaded galaxy has no spectrum?
Catalog galaxies use a **3-signal** composite score combining VAE reconstruction residual, AstroCLIP latent Mahalanobis distance, and image-spectrum disagreement (`AEF@1% = 4.03x`, `AEF@5% = 2.42x`). Live uploads lack an optical spectrum, so [backend/onnx_engine.py](../backend/onnx_engine.py) uses a **2-signal** validation-fitted 64-D PCA + Ledoit-Wolf precision matrix plus top-5 catalog kNN cosine distance (`AEF@1% = 2.25x`), persisted directly in `preprocess_config.json`.

### Q19. Why replace normalizing flows (`zuko`/`nflows`) with a 3-seed Truncated MDN?
Rational-quadratic spline flows rely on custom piecewise ops that fail clean ONNX opset 18 export. `dl/pillars/p06_mdn_uncertainty.py` trains an ensemble of `M=3` seeds × `K=10` Gaussians (`30` components truncated on `[0, 0.45]`, strict FP32 exact NLL via `torch.special.ndtr`), exporting cleanly with standard ops (`0.36 ms` CPU, `2.39 MB`, `max_abs_diff = 9.54e-6`). Applying the Law of Total Variance outputs both `aleatoric_std` and `epistemic_std`, flagging `6.64%` bimodal posteriors.

### Q20. How calibrated are the MDN redshift posteriors?
With validation spread temperature (`val_sigma_temp = 1.025`) baked into the ONNX forward graph, held-out test metrics reach `NLL = -2.319`, `CRPS = 0.0141`, `90% HDI empirical coverage = 86.88%` (sharpness `0.0759`), and `PIT Wasserstein-1 = 0.0207`. The slight under-coverage in the lowest PIT bin (`0.00-0.05`) is visibly surfaced in `/app/research` rather than hidden.

---

## 5. Cosmic Web GNNs, Photometric Ablation & ONNX Opset 18 Serving

### Q21. Why use a Residual Environment-Delta formulation (`f_self(x_i) + gamma * f_GNN`) in GATv2?
Standard GNN message passing can oversmooth node features and hurt performance relative to an isolated MLP when self-features are already strong. `dl/pillars/p07_cosmic_gnn.py` anchors predictions on a strong node-only trunk and learns a gated environmental residual, ensuring the graph never starts worse than the isolated baseline.

### Q22. Why did spectroscopic features yield only a tiny GNN gain, and how did the photometric ablation prove environmental signal?
When predicting spectroscopic quenching (`is_quenched_spec`) with rich spectral features already inside each node, single-galaxy features saturate (`Full Test`: Node-MLP `0.9632` vs GraphSAGE `0.9636` vs GATv2 `0.9630`; `Interior Core`: `0.9637` vs `0.9640` vs `0.9635`). Removing spectroscopic node features in the **photometric ablation** isolates genuine cosmic-web neighborhood lift: Residual GATv2 climbs to **AUROC `0.9559` / F1 `0.8749`**, beating Isolated Node-MLP (`0.9534` / `0.8699`).

### Q23. Why keep `vision_convnext_tiny` in FP32 instead of INT8?
In Colab's real AVX2 CPU benchmark (`dl_metrics.json`), dynamic INT8 dropped `vision_convnext_tiny` Macro-F1 by `1.25%` (violating our `< 0.5%` gate) AND ran slower (`22.02 ms` vs `16.50 ms` FP32) due to quant/dequant overhead on depthwise convolutions. Because the zero-drop FP32 model keeps the entire 15-file serving bundle at **`229.18 MiB < 300 MiB`**, shipping FP32 for ConvNeXt-Tiny while applying INT8 to `astroclip_img` (`85.4 -> 22.7 MB`, `12.6 -> 9.06 ms`, `-0.025%` parity) and `transit_patchtst` (`5.6 -> 1.55 MB`, `+0.082%` PR-AUC) is strictly superior.

### Q24. Why export with `ORT_ENABLE_EXTENDED` offline and serve with `ORT_DISABLE_ALL`?
Running full ORT graph optimization at container startup adds cold-start latency and spikes transient IR memory. Pre-optimizing offline with portable `ORT_ENABLE_EXTENDED` (avoiding AVX-512 `Nchwc` layout lock-in across laptop/cloud CPUs) lets [backend/onnx_engine.py](../backend/onnx_engine.py) load with `ORT_DISABLE_ALL`, `arena_extend_strategy="kSameAsRequested"`, `allow_spinning="0"`, and `set_denormal_as_zero="1"`.

### Q25. How did you handle PyTorch 2.14 `torch.export` dynamic batch failures and `onnxruntime` version skew?
PyTorch 2.14's `torch.export` raised `Invalid ranges [2:1]` when tracing a dynamic batch axis with dummy `B=1`, fixed by tracing with `B=2` while validating serving parity at `B=1` (`dl/pillars/p08_xai_onnx.py`). We also pinned `onnxruntime==1.32.0` identically across `requirements-local.txt` and `requirements-colab.txt` so pre-optimized graphs always load cleanly.

---

## 6. FastAPI/DuckDB Systems, Dual-Surface Frontend & GCP/Firebase Production Architecture

### Q26. What real concurrency bug showed up during Phase 5 QA, and how did you fix it?
When `/app/universe` opened, it fired ~28 concurrent `GET /api/sky/cutout/{obj_id}/raw` requests across uvicorn's worker threads. Scanning the `47.84 MB` single-row-group Zstd `cutouts_showcase.parquet` simultaneously triggered DuckDB `OutOfMemoryException` (`22/24` failed under a 24-thread burst). Serializing DuckDB cursors with `_db_lock` plus a bounded `128`-item `OrderedDict` LRU cache (`~0.76 MB`, lock order `_db_lock -> _cache_lock`, cache hits lock-free against DuckDB) resolved it cleanly (`24/24` cold, warm, and mixed bursts passing at `156.1 MB` RSS).

### Q27. How does the API defend against memory exhaustion, slowloris/upload bombs, and broken CORS on 500s?
[backend/main.py](../backend/main.py) guards POST bodies via `Content-Length` pre-checks plus 64 KiB streaming reads (`<= 5 MiB` -> `413`), bounds concurrent uploads with `asyncio.Semaphore(2)` (`503 SERVER_BUSY` + `Retry-After: 1`), keeps all 6 ORT sessions warm under a single `_infer_lock`, and registers the catch-all JSON 500 handler **inside** `CORSMiddleware` so error responses always preserve `Access-Control-Allow-Origin`.

### Q28. Why use a Dual-Surface frontend (`public/landing.html` via `beforeFiles` rewrite + Next.js `/app/*`)?
Wrapping a static marketing template with DOM-mutating animation scripts inside React 19 triggers hydration mismatches, Tailwind Preflight collisions, and extra JS payload on `/`. Serving unmodified `tasteskill 2.5.1` assets at `/` via `next.config.ts` `beforeFiles` rewrite (`no src/app/page.tsx`) keeps `/` at `355 KiB`, `FCP 184 ms`, `LCP 216 ms`, `CLS 0.009`, and **`GATE: PASS`**, while `/app/*` runs full React 19 + `three` + `echarts/core` workspaces sharing identical non-violet OKLCH tokens.

### Q29. How do you guarantee the Research Lab and README never drift from real model numbers?
`ResearchWorkspace.tsx` contains zero numeric metric constants and renders 100% from `GET /api/research/benchmarks`. [scripts/audit_metrics_consistency.py](../scripts/audit_metrics_consistency.py) validates `dl_metrics.json` against Pydantic `ResearchBenchmarksResponse`, scans `frontend/src/{app/app,components}/research` with a hardcode-detection regex (`0` hits), checks `#8B5CF6` / `<Link href="/">` bans, verifies `landing.html` hydrated object IDs exist in `sky_showcase.parquet`, and enforces `<!-- metric:... -->` parity inside `README.md`.

### Q30. Why deploy the backend on Cloud Run and the frontend on Firebase App Hosting with a \$10/month GCP credit?
Cloud Run (`2 vCPU`, `1 GiB`, `min=0`, `max=1`, `--cpu-throttling`, `--cpu-boost`) fits CosmoSight's `~220 MB` warm RSS comfortably, scales strictly to zero between demos, and eliminates local Docker requirements via `gcloud builds submit`. Pairing it with Firebase App Hosting (`1 vCPU`, `512 MiB`, `minInstances=0`) keeps both surfaces on Google's managed HTTPS stack at **\$0 to \$2/month** for typical portfolio traffic, backed by billing threshold alerts (\$5 / \$8 / \$10) and SHA256 artifact verification (`scripts/hydrate_artifacts.py`).
