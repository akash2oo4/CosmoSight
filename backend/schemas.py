"""Pydantic v2 OpenAPI schemas for all 12 CosmoSight API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SAFE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


# ---------------------------------------------------------------------------
# Uniform Error Envelope
# ---------------------------------------------------------------------------
class ErrorBody(BaseModel):
    code: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class IdLabel(BaseModel):
    id: int
    label: str


# ---------------------------------------------------------------------------
# Endpoint 1: GET /health
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    rss_mb: float
    rss_limit_mb: int
    ort_threads: int
    loaded_sessions: list[str]
    available_models: dict[str, bool]
    catalog_counts: dict[str, int]
    uptime_seconds: float


# ---------------------------------------------------------------------------
# Endpoint 2: GET /api/sky/field
# ---------------------------------------------------------------------------
class SkyBounds(BaseModel):
    ra_min: float
    ra_max: float
    dec_min: float
    dec_max: float


class SkyFieldObject(BaseModel):
    obj_id: str
    ra: float
    dec: float
    z_true: float
    z_pred: float
    morphology_id: int
    morphology_label: str
    anomaly_score: float
    mag_r: float | None = None


class SkyFieldResponse(BaseModel):
    total: int
    bounds: SkyBounds
    morphology_classes: list[IdLabel]
    objects: list[SkyFieldObject]


# ---------------------------------------------------------------------------
# Shared Multimodal Sub-Schemas (Endpoints 3 & 5)
# ---------------------------------------------------------------------------
class MorphologyProbItem(BaseModel):
    class_id: int
    label: str
    prob: float


class MorphologyPrediction(BaseModel):
    predicted_id: int
    predicted_label: str
    probabilities: list[MorphologyProbItem]
    epistemic_std: float


class PosteriorModeItem(BaseModel):
    z: float
    density: float


class RedshiftPosteriorResponse(BaseModel):
    z_grid: list[float]
    pdf: list[float]
    z_map: float
    z_mean: float
    z_std: float
    aleatoric_std: float
    epistemic_std: float
    hdi90_low: float
    hdi90_high: float
    hdi90_intervals: list[list[float]]
    is_bimodal: bool
    modes: list[PosteriorModeItem]


class EmissionLineMarker(BaseModel):
    name: str
    rest_angstrom: float
    observed_angstrom: float
    in_window: bool


class SpectrumData(BaseModel):
    wavelength_angstrom: list[float]
    flux: list[float]
    ivar_mask: list[int]
    spectral_attn: list[float]
    emission_lines: list[EmissionLineMarker]


class GalaxyCutoutsDetail(BaseModel):
    raw_url: str
    denoised_url: str
    denoise_psnr_db: float | None = None
    denoise_flux_err_pct: float | None = None
    cam_grid: list[list[float]]
    cam_size: int = 16
    vit_attn_grid: list[list[float]]


class GalaxyAnomalyDetail(BaseModel):
    score: float
    vae_recon_error: float
    latent_mahalanobis: float
    astroclip_disagreement: float
    reason_tag: str


class CosmicWebNode(BaseModel):
    obj_id: str
    ra: float
    dec: float
    delta_ra_arcmin: float
    delta_dec_arcmin: float
    z_true: float
    morphology_id: int
    morphology_label: str
    gnn_env_prob: float
    is_quenched_spec: bool | None = None
    is_center: bool


class CosmicWebEdge(BaseModel):
    src_obj_id: str
    dst_obj_id: str
    angular_sep_arcmin: float
    comoving_dist_mpc: float | None = None
    dv_kms: float | None = None
    gatv2_attn_weight: float


class CosmicWebDetail(BaseModel):
    gnn_env_prob: float
    mlp_env_prob: float
    is_quenched_spec: bool | None = None
    dn4000: float | None = None
    ew_halpha_a: float | None = None
    nodes: list[CosmicWebNode]
    edges: list[CosmicWebEdge]


# ---------------------------------------------------------------------------
# Endpoint 3: GET /api/sky/object/{obj_id}
# ---------------------------------------------------------------------------
class GalaxyDetailResponse(BaseModel):
    obj_id: str
    ra: float
    dec: float
    healpix_id: int
    z_true: float
    log_mstar: float | None = None
    mag_r: float | None = None
    cutouts: GalaxyCutoutsDetail
    morphology: MorphologyPrediction
    redshift_posterior: RedshiftPosteriorResponse
    spectrum: SpectrumData
    anomaly: GalaxyAnomalyDetail
    cosmic_web: CosmicWebDetail


# ---------------------------------------------------------------------------
# Endpoint 5: POST /api/sky/infer-upload
# ---------------------------------------------------------------------------
class UploadCutoutsDetail(BaseModel):
    raw_webp_b64: str
    denoised_webp_b64: str | None = None
    cam_grid: list[list[float]]
    cam_size: int = 16
    vit_attn_grid: list[list[float]]
    flux_conservation_err_pct: float | None = None


class NearestSpectrumMatch(BaseModel):
    rank: int
    obj_id: str
    cosine_similarity: float
    z_true: float
    morphology_id: int
    morphology_label: str
    cutout_raw_url: str


class SkyInferTimings(BaseModel):
    preprocess: float
    vision_cam: float
    astroclip: float
    retrieval: float
    redshift_posterior: float
    denoiser: float
    encode: float
    total_inference_ms: float


class SkyInferUploadResponse(BaseModel):
    input_format: str
    original_shape: list[int]
    warnings: list[str]
    cutouts: UploadCutoutsDetail
    anomaly_img_score: float
    morphology: MorphologyPrediction
    redshift_posterior: RedshiftPosteriorResponse
    nearest_spectra: list[NearestSpectrumMatch]
    timings_ms: SkyInferTimings


# ---------------------------------------------------------------------------
# Endpoints 6–8: Latent Universe & Cross-Modal Retrieval
# ---------------------------------------------------------------------------
class UniversePoint(BaseModel):
    obj_id: str
    x: float
    y: float
    z: float
    z_true: float
    morphology_id: int
    morphology_label: str
    anomaly_score: float
    cutout_raw_url: str


class UniverseUmapResponse(BaseModel):
    total: int
    morphology_classes: list[IdLabel]
    points: list[UniversePoint]


class SpectrumPreview(BaseModel):
    wavelength_angstrom: list[float]
    flux: list[float]


class RetrievalMatchItem(BaseModel):
    rank: int
    obj_id: str
    cosine_similarity: float
    is_exact_match: bool
    z_true: float
    morphology_id: int
    morphology_label: str
    anomaly_score: float
    cutout_raw_url: str
    spectrum_preview: SpectrumPreview


class RetrievalResponse(BaseModel):
    mode: Literal["image-to-spectrum", "spectrum-to-image", "image-to-image"]
    query_obj_id: str
    query_z_true: float
    query_morphology_label: str
    query_cutout_raw_url: str
    latency_ms: float
    results: list[RetrievalMatchItem]


class AnomalyCatalogItem(BaseModel):
    rank: int
    obj_id: str
    ra: float
    dec: float
    z_true: float
    morphology_id: int
    morphology_label: str
    anomaly_score: float
    anomaly_vae_recon: float
    anomaly_mahalanobis: float
    anomaly_clip_disagree: float
    reason_tag: str
    cutout_raw_url: str
    cutout_denoised_url: str


class AnomaliesResponse(BaseModel):
    total_catalog: int
    limit: int
    offset: int
    items: list[AnomalyCatalogItem]


# ---------------------------------------------------------------------------
# Endpoints 9–11: Exoplanet Transits
# ---------------------------------------------------------------------------
class TransitTargetSummary(BaseModel):
    star_id: str
    mission: str
    true_label: str
    period_days: float
    duration_hours: float
    transit_depth_ppm: float
    bls_snr: float | None = None
    patchtst_planet_prob: float


class TransitsListResponse(BaseModel):
    total: int
    classes: list[IdLabel]
    targets: list[TransitTargetSummary]


class TransitGlobalView(BaseModel):
    time: list[float]
    flux: list[float]
    valid_mask: list[int]
    attention: list[float]


class TransitLocalView(BaseModel):
    phase: list[float]
    flux: list[float]
    attention: list[float]


class TransitClassProb(BaseModel):
    class_id: int
    label: str
    prob: float


class TransitVerdict(BaseModel):
    model: Literal[
        "PatchTST Transformer",
        "Dual-View 1D-ResNet",
        "BLS + LightGBM Baseline",
    ]
    predicted_label: str
    probabilities: list[TransitClassProb]
    epistemic_std: float | None = None
    latency_ms: float | None = None


class TransitDetailResponse(BaseModel):
    star_id: str
    mission: str
    true_label: str
    period_days: float
    epoch_t0_btjd: float
    duration_hours: float
    transit_depth_ppm: float
    bls_snr: float | None = None
    radius_ratio: float | None = None
    stellar_teff_k: float | None = None
    global_view: TransitGlobalView
    local_view: TransitLocalView
    verdicts: list[TransitVerdict]


class TransitInferTimings(BaseModel):
    parse_and_bin: float
    patchtst_onnx: float
    resnet1d_onnx: float
    total_inference_ms: float


class TransitInferUploadResponse(BaseModel):
    rows_parsed: int
    rows_dropped_nan: int
    phase_folded: bool
    used_period_days: float | None = None
    used_t0_days: float | None = None
    warnings: list[str]
    global_view: TransitGlobalView
    local_view: TransitLocalView
    verdicts: list[TransitVerdict]
    timings_ms: TransitInferTimings


# ---------------------------------------------------------------------------
# Endpoint 12: GET /api/research/benchmarks (Matches dl_metrics.json §3.4)
# ---------------------------------------------------------------------------
class ResearchDatasetsSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    healpix_order: int
    healpix_nside: int
    min_boundary_gap_deg: float
    sky_leakage_overlap_count: int
    star_leakage_overlap_count: int
    mmu_counts: dict[str, int]
    gz10_counts: dict[str, int]
    tess_counts: dict[str, int]


class VisionLeaderboardEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    paradigm: str
    is_serving: bool = False
    params_m: float
    macro_f1: float
    top1_acc: float
    merger_pr_auc: float
    ece: float
    throughput_img_s: float = 0.0


class SequenceLeaderboardEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    paradigm: str
    params_m: float
    pr_auc: float
    roc_auc: float
    recall_at_1pct_fpr: float
    macro_f1: float
    cpu_latency_ms: float = 0.0


class SSLLabelEfficiency(BaseModel):
    model_config = ConfigDict(extra="allow")

    fractions_pct: list[int]
    scratch_vit_macro_f1: list[float]
    mae_linear_macro_f1: list[float]
    mae_finetune_macro_f1: list[float]
    mae_knn20_acc: float


class RedshiftScatterPoint(BaseModel):
    z_true: float
    z_pred: float


class AstroCLIPMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    i2s_recall_at_1: float
    i2s_recall_at_5: float
    i2s_recall_at_10: float
    i2s_med_rank: float
    s2i_recall_at_1: float
    s2i_recall_at_5: float
    s2i_recall_at_10: float
    s2i_med_rank: float
    redshift_knn_sigma_nmad: float
    redshift_mlp_sigma_nmad: float
    redshift_outlier_rate_pct: float
    redshift_r2: float
    redshift_scatter_sample: list[RedshiftScatterPoint] = Field(default_factory=list)


class GenerativeAnomalyMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    denoiser_psnr_db: float
    denoiser_ssim: float
    denoiser_flux_err_pct: float
    anomaly_3sig_aef_1pct: float
    anomaly_3sig_aef_5pct: float
    anomaly_3sig_auroc: float
    anomaly_2sig_live_aef_1pct: float
    anomaly_2sig_live_aef_5pct: float


class EpistemicAuditEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    method: str
    ece: float
    nll: float
    brier: float


class UncertaintyMDNMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    nll: float
    crps: float
    coverage_90_pct: float
    hdi90_sharpness: float
    bimodal_fraction_pct: float
    pit_ks_stat: float
    pit_ks_pvalue: float
    pit_w1: float
    pit_bin_edges: list[float]
    pit_bin_densities: list[float]
    epistemic_audit: list[EpistemicAuditEntry] = Field(default_factory=list)


class GNNLeaderboardEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    regime: str
    params_m: float
    auroc: float
    pr_auc: float
    f1: float


class ONNXQuantizationEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_key: str
    pytorch_fp32_ms: float
    onnx_fp32_ms: float
    onnx_int8_ms: float
    fp32_size_mb: float
    int8_size_mb: float
    rss_mb: float
    metric_name: str
    metric_delta_pct: float
    max_fp32_abs_diff: float
    cam_max_abs_diff: float


class ResearchBenchmarksResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str
    generated_at_utc: str
    datasets: ResearchDatasetsSummary
    vision_leaderboard: list[VisionLeaderboardEntry]
    sequence_leaderboard: list[SequenceLeaderboardEntry]
    ssl_label_efficiency: SSLLabelEfficiency
    astroclip: AstroCLIPMetrics
    generative_anomaly: GenerativeAnomalyMetrics
    uncertainty_mdn: UncertaintyMDNMetrics
    gnn_leaderboard: list[GNNLeaderboardEntry]
    onnx_quantization: list[ONNXQuantizationEntry]
