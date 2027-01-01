/**
 * Exact TypeScript mirror of backend/schemas.py (all 12 CosmoSight API endpoints).
 */

// ---------------------------------------------------------------------------
// Uniform Error Envelope
// ---------------------------------------------------------------------------
export interface ErrorBody {
  code: string;
  message: string;
  detail: Record<string, unknown>;
}

export interface ErrorEnvelope {
  error: ErrorBody;
}

export interface IdLabel {
  id: number;
  label: string;
}

// ---------------------------------------------------------------------------
// Endpoint 1: GET /health
// ---------------------------------------------------------------------------
export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  rss_mb: number;
  rss_limit_mb: number;
  ort_threads: number;
  loaded_sessions: string[];
  available_models: Record<string, boolean>;
  catalog_counts: Record<string, number>;
  uptime_seconds: number;
}

// ---------------------------------------------------------------------------
// Endpoint 2: GET /api/sky/field
// ---------------------------------------------------------------------------
export interface SkyBounds {
  ra_min: number;
  ra_max: number;
  dec_min: number;
  dec_max: number;
}

export interface SkyFieldObject {
  obj_id: string;
  ra: number;
  dec: number;
  z_true: number;
  z_pred: number;
  morphology_id: number;
  morphology_label: string;
  anomaly_score: number;
  mag_r: number | null;
}

export interface SkyFieldResponse {
  total: number;
  bounds: SkyBounds;
  morphology_classes: IdLabel[];
  objects: SkyFieldObject[];
}

// ---------------------------------------------------------------------------
// Shared Multimodal Sub-Schemas (Endpoints 3 & 5)
// ---------------------------------------------------------------------------
export interface MorphologyProbItem {
  class_id: number;
  label: string;
  prob: number;
}

export interface MorphologyPrediction {
  predicted_id: number;
  predicted_label: string;
  probabilities: MorphologyProbItem[];
  epistemic_std: number;
}

export interface PosteriorModeItem {
  z: number;
  density: number;
}

export interface RedshiftPosteriorResponse {
  z_grid: number[];
  pdf: number[];
  z_map: number;
  z_mean: number;
  z_std: number;
  aleatoric_std: number;
  epistemic_std: number;
  hdi90_low: number;
  hdi90_high: number;
  hdi90_intervals: number[][];
  is_bimodal: boolean;
  modes: PosteriorModeItem[];
}

export interface EmissionLineMarker {
  name: string;
  rest_angstrom: number;
  observed_angstrom: number;
  in_window: boolean;
}

export interface SpectrumData {
  wavelength_angstrom: number[];
  flux: number[];
  ivar_mask: number[];
  spectral_attn: number[];
  emission_lines: EmissionLineMarker[];
}

export interface GalaxyCutoutsDetail {
  raw_url: string;
  denoised_url: string;
  denoise_psnr_db: number | null;
  denoise_flux_err_pct: number | null;
  cam_grid: number[][];
  cam_size: number;
  vit_attn_grid: number[][];
}

export interface GalaxyAnomalyDetail {
  score: number;
  vae_recon_error: number;
  latent_mahalanobis: number;
  astroclip_disagreement: number;
  reason_tag: string;
}

export interface CosmicWebNode {
  obj_id: string;
  ra: number;
  dec: number;
  delta_ra_arcmin: number;
  delta_dec_arcmin: number;
  z_true: number;
  morphology_id: number;
  morphology_label: string;
  gnn_env_prob: number;
  is_quenched_spec: boolean | null;
  is_center: boolean;
}

export interface CosmicWebEdge {
  src_obj_id: string;
  dst_obj_id: string;
  angular_sep_arcmin: number;
  comoving_dist_mpc: number | null;
  dv_kms: number | null;
  gatv2_attn_weight: number;
}

export interface CosmicWebDetail {
  gnn_env_prob: number;
  mlp_env_prob: number;
  is_quenched_spec: boolean | null;
  dn4000: number | null;
  ew_halpha_a: number | null;
  nodes: CosmicWebNode[];
  edges: CosmicWebEdge[];
}

// ---------------------------------------------------------------------------
// Endpoint 3: GET /api/sky/object/{obj_id}
// ---------------------------------------------------------------------------
export interface GalaxyDetailResponse {
  obj_id: string;
  ra: number;
  dec: number;
  healpix_id: number;
  z_true: number;
  log_mstar: number | null;
  mag_r: number | null;
  cutouts: GalaxyCutoutsDetail;
  morphology: MorphologyPrediction;
  redshift_posterior: RedshiftPosteriorResponse;
  spectrum: SpectrumData;
  anomaly: GalaxyAnomalyDetail;
  cosmic_web: CosmicWebDetail;
}

// ---------------------------------------------------------------------------
// Endpoint 5: POST /api/sky/infer-upload
// ---------------------------------------------------------------------------
export interface UploadCutoutsDetail {
  raw_webp_b64: string;
  denoised_webp_b64: string | null;
  cam_grid: number[][];
  cam_size: number;
  vit_attn_grid: number[][];
  flux_conservation_err_pct: number | null;
}

export interface NearestSpectrumMatch {
  rank: number;
  obj_id: string;
  cosine_similarity: number;
  z_true: number;
  morphology_id: number;
  morphology_label: string;
  cutout_raw_url: string;
}

export interface SkyInferTimings {
  preprocess: number;
  vision_cam: number;
  astroclip: number;
  retrieval: number;
  redshift_posterior: number;
  denoiser: number;
  encode: number;
  total_inference_ms: number;
}

export interface SkyInferUploadResponse {
  input_format: string;
  original_shape: number[];
  warnings: string[];
  cutouts: UploadCutoutsDetail;
  anomaly_img_score: number;
  morphology: MorphologyPrediction;
  redshift_posterior: RedshiftPosteriorResponse;
  nearest_spectra: NearestSpectrumMatch[];
  timings_ms: SkyInferTimings;
}

// ---------------------------------------------------------------------------
// Endpoints 6-8: Latent Universe & Cross-Modal Retrieval
// ---------------------------------------------------------------------------
export type RetrievalMode =
  | "image-to-spectrum"
  | "spectrum-to-image"
  | "image-to-image";

export interface UniversePoint {
  obj_id: string;
  x: number;
  y: number;
  z: number;
  z_true: number;
  morphology_id: number;
  morphology_label: string;
  anomaly_score: number;
  cutout_raw_url: string;
}

export interface UniverseUmapResponse {
  total: number;
  morphology_classes: IdLabel[];
  points: UniversePoint[];
}

export interface SpectrumPreview {
  wavelength_angstrom: number[];
  flux: number[];
}

export interface RetrievalMatchItem {
  rank: number;
  obj_id: string;
  cosine_similarity: number;
  is_exact_match: boolean;
  z_true: number;
  morphology_id: number;
  morphology_label: string;
  anomaly_score: number;
  cutout_raw_url: string;
  spectrum_preview: SpectrumPreview;
}

export interface RetrievalResponse {
  mode: RetrievalMode;
  query_obj_id: string;
  query_z_true: number;
  query_morphology_label: string;
  query_cutout_raw_url: string;
  latency_ms: number;
  results: RetrievalMatchItem[];
}

export interface AnomalyCatalogItem {
  rank: number;
  obj_id: string;
  ra: number;
  dec: number;
  z_true: number;
  morphology_id: number;
  morphology_label: string;
  anomaly_score: number;
  anomaly_vae_recon: number;
  anomaly_mahalanobis: number;
  anomaly_clip_disagree: number;
  reason_tag: string;
  cutout_raw_url: string;
  cutout_denoised_url: string;
}

export interface AnomaliesResponse {
  total_catalog: number;
  limit: number;
  offset: number;
  items: AnomalyCatalogItem[];
}

// ---------------------------------------------------------------------------
// Endpoints 9-11: Exoplanet Transits
// ---------------------------------------------------------------------------
export type TransitModelName =
  | "PatchTST Transformer"
  | "Dual-View 1D-ResNet"
  | "BLS + LightGBM Baseline";

export interface TransitTargetSummary {
  star_id: string;
  mission: string;
  true_label: string;
  period_days: number;
  duration_hours: number;
  transit_depth_ppm: number;
  bls_snr: number | null;
  patchtst_planet_prob: number;
}

export interface TransitsListResponse {
  total: number;
  classes: IdLabel[];
  targets: TransitTargetSummary[];
}

export interface TransitGlobalView {
  time: number[];
  flux: number[];
  valid_mask: number[];
  attention: number[];
}

export interface TransitLocalView {
  phase: number[];
  flux: number[];
  attention: number[];
}

export interface TransitClassProb {
  class_id: number;
  label: string;
  prob: number;
}

export interface TransitVerdict {
  model: TransitModelName;
  predicted_label: string;
  probabilities: TransitClassProb[];
  epistemic_std: number | null;
  latency_ms: number | null;
}

export interface TransitDetailResponse {
  star_id: string;
  mission: string;
  true_label: string;
  period_days: number;
  epoch_t0_btjd: number;
  duration_hours: number;
  transit_depth_ppm: number;
  bls_snr: number | null;
  radius_ratio: number | null;
  stellar_teff_k: number | null;
  global_view: TransitGlobalView;
  local_view: TransitLocalView;
  verdicts: TransitVerdict[];
}

export interface TransitInferTimings {
  parse_and_bin: number;
  patchtst_onnx: number;
  resnet1d_onnx: number;
  total_inference_ms: number;
}

export interface TransitInferUploadResponse {
  rows_parsed: number;
  rows_dropped_nan: number;
  phase_folded: boolean;
  used_period_days: number | null;
  used_t0_days: number | null;
  warnings: string[];
  global_view: TransitGlobalView;
  local_view: TransitLocalView;
  verdicts: TransitVerdict[];
  timings_ms: TransitInferTimings;
}

// ---------------------------------------------------------------------------
// Endpoint 12: GET /api/research/benchmarks
// ---------------------------------------------------------------------------
export interface ResearchDatasetsSummary {
  healpix_order: number;
  healpix_nside: number;
  min_boundary_gap_deg: number;
  sky_leakage_overlap_count: number;
  star_leakage_overlap_count: number;
  mmu_counts: Record<string, number>;
  gz10_counts: Record<string, number>;
  tess_counts: Record<string, number>;
}

export interface VisionLeaderboardEntry {
  model: string;
  paradigm: string;
  is_serving: boolean;
  params_m: number;
  macro_f1: number;
  top1_acc: number;
  merger_pr_auc: number;
  ece: number;
  throughput_img_s: number;
}

export interface SequenceLeaderboardEntry {
  model: string;
  paradigm: string;
  params_m: number;
  pr_auc: number;
  roc_auc: number;
  recall_at_1pct_fpr: number;
  macro_f1: number;
  cpu_latency_ms: number;
}

export interface SSLLabelEfficiency {
  fractions_pct: number[];
  scratch_vit_macro_f1: number[];
  mae_linear_macro_f1: number[];
  mae_finetune_macro_f1: number[];
  mae_knn20_acc: number;
}

export interface RedshiftScatterPoint {
  z_true: number;
  z_pred: number;
}

export interface AstroCLIPMetrics {
  i2s_recall_at_1: number;
  i2s_recall_at_5: number;
  i2s_recall_at_10: number;
  i2s_med_rank: number;
  s2i_recall_at_1: number;
  s2i_recall_at_5: number;
  s2i_recall_at_10: number;
  s2i_med_rank: number;
  redshift_knn_sigma_nmad: number;
  redshift_mlp_sigma_nmad: number;
  redshift_outlier_rate_pct: number;
  redshift_r2: number;
  redshift_scatter_sample: RedshiftScatterPoint[];
}

export interface GenerativeAnomalyMetrics {
  denoiser_psnr_db: number;
  denoiser_ssim: number;
  denoiser_flux_err_pct: number;
  anomaly_3sig_aef_1pct: number;
  anomaly_3sig_aef_5pct: number;
  anomaly_3sig_auroc: number;
  anomaly_2sig_live_aef_1pct: number;
  anomaly_2sig_live_aef_5pct: number;
}

export interface EpistemicAuditEntry {
  model: string;
  method: string;
  ece: number;
  nll: number;
  brier: number;
}

export interface UncertaintyMDNMetrics {
  nll: number;
  crps: number;
  coverage_90_pct: number;
  hdi90_sharpness: number;
  bimodal_fraction_pct: number;
  pit_ks_stat: number;
  pit_ks_pvalue: number;
  pit_w1: number;
  pit_bin_edges: number[];
  pit_bin_densities: number[];
  epistemic_audit: EpistemicAuditEntry[];
}

export interface GNNLeaderboardEntry {
  model: string;
  regime: string;
  params_m: number;
  auroc: number;
  pr_auc: number;
  f1: number;
}

export interface ONNXQuantizationEntry {
  model_key: string;
  pytorch_fp32_ms: number;
  onnx_fp32_ms: number;
  onnx_int8_ms: number;
  fp32_size_mb: number;
  int8_size_mb: number;
  rss_mb: number;
  metric_name: string;
  metric_delta_pct: number;
  max_fp32_abs_diff: number;
  cam_max_abs_diff: number;
}

export interface ResearchBenchmarksResponse {
  schema_version: string;
  generated_at_utc: string;
  datasets: ResearchDatasetsSummary;
  vision_leaderboard: VisionLeaderboardEntry[];
  sequence_leaderboard: SequenceLeaderboardEntry[];
  ssl_label_efficiency: SSLLabelEfficiency;
  astroclip: AstroCLIPMetrics;
  generative_anomaly: GenerativeAnomalyMetrics;
  uncertainty_mdn: UncertaintyMDNMetrics;
  gnn_leaderboard: GNNLeaderboardEntry[];
  onnx_quantization: ONNXQuantizationEntry[];
}
