"""Pre-optimized ONNX Runtime CPU serving engine for CosmoSight.

Design invariants:
- Loads pre-optimized Phase 3 ONNX opset 18 models with ``ORT_DISABLE_ALL``
  (zero startup graph optimization latency, zero transient IR RSS spike).
- Uses ``arena_extend_strategy = "kSameAsRequested"``, ``allow_spinning = "0"``,
  and ``set_denormal_as_zero = "1"``.
- Lazy-loads all 6 serving models (~70 MB disk, ~155 MB RAM total) on first use
  and keeps them warmly resident simultaneously guarded by a single ``_infer_lock``
  (no premature LRU thrashing or glibc ``malloc_trim`` calls).
- Computes live 2-signal image-only anomaly scores using validation-fitted 64-D PCA +
  Ledoit-Wolf calibration loaded directly from ``preprocess_config.json``.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnxruntime as ort
import psutil

from backend.config import APIError, Settings
from backend.preprocessing import (
    PreprocessedGalaxy,
    PreprocessedLightCurve,
    compute_flux_conservation_err_pct,
    compute_forward_cam,
    encode_webp_data_uri,
    summarize_redshift_posterior,
    upsample_1d_attention,
)

if TYPE_CHECKING:
    from backend.catalog_store import CatalogStore

_PROC = psutil.Process()


def get_process_rss_mb() -> float:
    """Return current resident set size (RSS) of the backend process in MiB."""
    return round(_PROC.memory_info().rss / (1024.0 * 1024.0), 2)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.maximum(np.sum(ex, axis=axis, keepdims=True), 1e-12)).astype(np.float32)


class ONNXModelManager:
    """Thread-safe lazy loader and CPU inference runner for CosmoSight's 6 serving ONNX models."""

    def __init__(self, settings: Settings, preprocess_config: dict[str, Any]) -> None:
        self.settings = settings
        self.cfg = preprocess_config
        self.models_dir: Path = settings.models_onnx_dir
        self._model_files: dict[str, str] = dict(self.cfg["serving_models"])
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._infer_lock = threading.Lock()
        self.available_models: dict[str, bool] = self._scan_available_models()

        # Pre-parse validation-fitted 64-D PCA + Ledoit-Wolf live anomaly calibration (0.4 ms CPU)
        self._anom_cal = self._init_anomaly_calibration(self.cfg.get("anomaly_val_calibration"))

    def _scan_available_models(self) -> dict[str, bool]:
        return {
            key: (self.models_dir / fname).is_file()
            for key, fname in self._model_files.items()
        }

    @staticmethod
    def _init_anomaly_calibration(raw: dict[str, Any] | None) -> dict[str, Any] | None:
        if not raw or "clip_mu_256" not in raw:
            return None
        if "pca_components_kx256" in raw and "prec_kxk" in raw:
            return {
                "mu": np.asarray(raw["clip_mu_256"], dtype=np.float64),
                "pca": np.asarray(raw["pca_components_kx256"], dtype=np.float64),
                "prec": np.asarray(raw["prec_kxk"], dtype=np.float64),
                "stats": raw.get("stats", {}),
                "weights": raw.get("live_weights", {"mah_clip": 0.5, "knn_clip": 0.5}),
            }
        return None

    def _create_session(self, model_path: Path) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.intra_op_num_threads = int(self.settings.ort_threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        opts.add_session_config_entry("session.set_denormal_as_zero", "1")
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})],
        )

    @property
    def loaded_session_keys(self) -> list[str]:
        return list(self._sessions.keys())

    def get_session(self, key: str) -> ort.InferenceSession:
        """Return warm ORT session for ``key``, lazy-loading on first access."""
        sess = self._sessions.get(key)
        if sess is not None:
            return sess
        fname = self._model_files.get(key)
        if fname is None:
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message=f"Unknown serving model key '{key}'.",
                detail={"missing_artifacts": [key]},
            )
        mpath = self.models_dir / fname
        if not mpath.is_file():
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message=f"Required ONNX model '{fname}' is missing from {self.models_dir}.",
                detail={"missing_artifacts": [f"models_onnx/{fname}"]},
            )
        sess = self._create_session(mpath)
        self._sessions[key] = sess
        self.available_models[key] = True
        return sess

    @staticmethod
    def _run_named(sess: ort.InferenceSession, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out_names = [o.name for o in sess.get_outputs()]
        outputs = sess.run(out_names, feed)
        return dict(zip(out_names, outputs, strict=True))

    def compute_live_anomaly_score(
        self, emb_256: np.ndarray, catalog_img_embeddings: np.ndarray | None
    ) -> float:
        """2-signal live image-only anomaly score: ``0.50 * s_mah_clip + 0.50 * s_knn_clip``."""
        emb = np.asarray(emb_256, dtype=np.float32).ravel()
        emb = emb / max(float(np.linalg.norm(emb)), 1e-8)

        cal = self._anom_cal
        if cal is None:
            # Graceful fallback when preprocess_config.json lacks val calibration (unit stubs)
            if catalog_img_embeddings is not None and catalog_img_embeddings.shape[0] >= 5:
                sims = catalog_img_embeddings @ emb
                top5 = np.partition(sims, -5)[-5:]
                return round(float(1.0 - np.mean(top5)), 4)
            return 0.0

        centered = emb.astype(np.float64) - cal["mu"]
        proj = cal["pca"] @ centered  # (K,)
        raw_mah = float(np.sqrt(max(float(proj @ cal["prec"] @ proj), 0.0)))

        mah_stat = cal["stats"].get("mah_clip", {"median": 0.0, "mad": 1.0})
        s_mah = (raw_mah - float(mah_stat["median"])) / max(float(mah_stat["mad"]), 1e-6)

        if catalog_img_embeddings is not None and catalog_img_embeddings.shape[0] >= 1:
            k_eff = min(5, int(catalog_img_embeddings.shape[0]))
            sims = catalog_img_embeddings @ emb
            top_k = np.partition(sims, -k_eff)[-k_eff:]
            raw_knn = float(1.0 - np.mean(top_k))
            knn_stat = cal["stats"].get("knn_clip", {"median": 0.0, "mad": 1.0})
            s_knn = (raw_knn - float(knn_stat["median"])) / max(float(knn_stat["mad"]), 1e-6)
        else:
            s_knn = s_mah

        w = cal["weights"]
        score = float(w.get("mah_clip", 0.5)) * s_mah + float(w.get("knn_clip", 0.5)) * s_knn
        return round(float(score), 4)

    def infer_galaxy(
        self,
        pre: PreprocessedGalaxy,
        catalog: CatalogStore,
        preprocess_ms: float,
        include_denoise: bool = True,
        top_k_spectra: int = 5,
    ) -> dict[str, Any]:
        """Run full live single-galaxy ONNX CPU pipeline under a single serialized lock."""
        required = ["vision_convnext_tiny", "astroclip_img", "redshift_mdn"]
        if include_denoise:
            required.append("vae_denoiser")
        missing = [
            f"models_onnx/{self._model_files[k]}"
            for k in required
            if not (self.models_dir / self._model_files[k]).is_file() and k not in self._sessions
        ]
        if missing:
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message="One or more required galaxy ONNX serving models are missing.",
                detail={"missing_artifacts": missing},
            )

        gz_classes: list[str] = list(self.cfg["taxonomies"]["gz10_classes"])
        x_in = pre.model_tensor

        with self._infer_lock:
            # Stage 2: ConvNeXt-Tiny INT8 + Pure-NumPy Forward-Only CAM
            t0 = time.perf_counter()
            cn_out = self._run_named(self.get_session("vision_convnext_tiny"), {"image": x_in})
            probs = _softmax(cn_out["logits"][0])
            pred_id = int(np.argmax(probs))
            if "ensemble_logits" in cn_out:
                ens_probs = _softmax(cn_out["ensemble_logits"][0], axis=-1)
                ep_std = float(np.std(ens_probs, axis=0).mean())
            else:
                ep_std = 0.0
            cam_grid = compute_forward_cam(
                cn_out["feature_map"], cn_out["classifier_weights"], pred_id, out_size=16
            )
            vision_ms = (time.perf_counter() - t0) * 1000.0

            # Stage 3: AstroCLIP Image Encoder INT8 + native 8x8 ViT Attention Rollout
            t1 = time.perf_counter()
            clip_out = self._run_named(self.get_session("astroclip_img"), {"image": x_in})
            emb = np.asarray(clip_out["embedding"][0], dtype=np.float32)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-8)
            if "vit_attn_rollout" in clip_out:
                ro = np.clip(np.asarray(clip_out["vit_attn_rollout"][0], dtype=np.float32), 0.0, 1.0)
                vit_grid = [[round(float(v), 4) for v in row] for row in ro]
            else:
                vit_grid = [[0.0] * 8 for _ in range(8)]
            clip_ms = (time.perf_counter() - t1) * 1000.0

            # Stage 4: BLAS sgemv Top-K nearest spectra + 2-signal live anomaly score
            t2 = time.perf_counter()
            nearest_spectra = catalog.search_nearest_spectra_by_embedding(emb, k=top_k_spectra)
            anomaly_img_score = self.compute_live_anomaly_score(emb, catalog.embeddings_img)
            retrieval_ms = (time.perf_counter() - t2) * 1000.0

            # Stage 5: 3-Seed Truncated Conditional MDN Redshift Posterior (FP32)
            t3 = time.perf_counter()
            mdn_out = self._run_named(
                self.get_session("redshift_mdn"), {"embedding": emb[None, :].astype(np.float32)}
            )
            posterior = summarize_redshift_posterior(
                z_grid=mdn_out["z_grid"],
                pdf_raw=mdn_out["pdf"][0],
                cfg=self.cfg,
                z_mean_override=float(mdn_out["z_mean"][0]) if "z_mean" in mdn_out else None,
                aleatoric_std=float(mdn_out["aleatoric_std"][0]) if "aleatoric_std" in mdn_out else None,
                epistemic_std=float(mdn_out["epistemic_std"][0]) if "epistemic_std" in mdn_out else None,
            )
            redshift_ms = (time.perf_counter() - t3) * 1000.0

            # Stage 6: Optional Slim Conditional Denoising U-Net (FP32)
            denoised_rgb_01: np.ndarray | None = None
            flux_err_pct: float | None = None
            if include_denoise:
                t4 = time.perf_counter()
                dn_out = self._run_named(self.get_session("vae_denoiser"), {"image": x_in})
                denoised_rgb_01 = np.clip(np.asarray(dn_out["denoised_image"][0], dtype=np.float32), 0.0, 1.0)
                flux_err_pct = compute_flux_conservation_err_pct(pre.display_rgb_01, denoised_rgb_01)
                denoiser_ms = (time.perf_counter() - t4) * 1000.0
            else:
                denoiser_ms = 0.0

        # Stage 7: Encode WebP base64 previews outside inference lock
        t5 = time.perf_counter()
        raw_b64 = encode_webp_data_uri(pre.display_rgb_01, quality=85)
        denoised_b64 = encode_webp_data_uri(denoised_rgb_01, quality=85) if denoised_rgb_01 is not None else None
        encode_ms = (time.perf_counter() - t5) * 1000.0

        total_ms = preprocess_ms + vision_ms + clip_ms + retrieval_ms + redshift_ms + denoiser_ms + encode_ms
        prob_items = sorted(
            [
                {"class_id": i, "label": gz_classes[i], "prob": round(float(probs[i]), 5)}
                for i in range(len(gz_classes))
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        return {
            "input_format": pre.input_format,
            "original_shape": pre.original_shape,
            "warnings": pre.warnings,
            "cutouts": {
                "raw_webp_b64": raw_b64,
                "denoised_webp_b64": denoised_b64,
                "cam_grid": cam_grid,
                "cam_size": 16,
                "vit_attn_grid": vit_grid,
                "flux_conservation_err_pct": flux_err_pct,
            },
            "anomaly_img_score": anomaly_img_score,
            "morphology": {
                "predicted_id": pred_id,
                "predicted_label": gz_classes[pred_id],
                "probabilities": prob_items,
                "epistemic_std": round(ep_std, 5),
            },
            "redshift_posterior": posterior,
            "nearest_spectra": nearest_spectra,
            "timings_ms": {
                "preprocess": round(preprocess_ms, 2),
                "vision_cam": round(vision_ms, 2),
                "astroclip": round(clip_ms, 2),
                "retrieval": round(retrieval_ms, 2),
                "redshift_posterior": round(redshift_ms, 2),
                "denoiser": round(denoiser_ms, 2),
                "encode": round(encode_ms, 2),
                "total_inference_ms": round(total_ms, 2),
            },
        }

    def infer_lightcurve(
        self, pre: PreprocessedLightCurve, parse_and_bin_ms: float
    ) -> dict[str, Any]:
        """Run live exoplanet transit PatchTST + Dual-View 1D-ResNet ONNX inference."""
        required = ["transit_patchtst", "transit_resnet1d"]
        missing = [
            f"models_onnx/{self._model_files[k]}"
            for k in required
            if not (self.models_dir / self._model_files[k]).is_file() and k not in self._sessions
        ]
        if missing:
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message="One or more required transit ONNX serving models are missing.",
                detail={"missing_artifacts": missing},
            )

        lc_classes: list[str] = list(self.cfg["taxonomies"]["lc_classes"])
        feed = {
            "global_view": pre.global_view[None, :].astype(np.float32),
            "global_valid_mask": pre.global_valid_mask[None, :].astype(np.float32),
            "local_view": pre.local_view[None, :].astype(np.float32),
            "local_valid_mask": pre.local_valid_mask[None, :].astype(np.float32),
        }

        with self._infer_lock:
            t0 = time.perf_counter()
            pt_out = self._run_named(self.get_session("transit_patchtst"), feed)
            pt_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            r1_out = self._run_named(self.get_session("transit_resnet1d"), feed)
            r1_ms = (time.perf_counter() - t1) * 1000.0

        def _build_verdict(model_name: str, out_map: dict[str, np.ndarray], lat_ms: float) -> dict[str, Any]:
            probs = _softmax(out_map["logits"][0])
            pred_id = int(np.argmax(probs))
            if "ensemble_logits" in out_map:
                ep = float(np.std(_softmax(out_map["ensemble_logits"][0], axis=-1), axis=0).mean())
            else:
                ep = None
            return {
                "model": model_name,
                "predicted_label": lc_classes[pred_id],
                "probabilities": [
                    {"class_id": i, "label": lc_classes[i], "prob": round(float(probs[i]), 5)}
                    for i in range(len(lc_classes))
                ],
                "epistemic_std": round(ep, 5) if ep is not None else None,
                "latency_ms": round(lat_ms, 2),
            }

        global_attn = upsample_1d_attention(
            pt_out.get("temporal_attn", np.zeros((1, 80), dtype=np.float32))[0],
            pre.global_view.size,
        )
        local_attn = upsample_1d_attention(
            pt_out.get("local_attn", np.zeros((1, 40), dtype=np.float32))[0],
            pre.local_view.size,
        )

        verdicts = [
            _build_verdict("PatchTST Transformer", pt_out, pt_ms),
            _build_verdict("Dual-View 1D-ResNet", r1_out, r1_ms),
        ]

        return {
            "rows_parsed": pre.rows_parsed,
            "rows_dropped_nan": pre.rows_dropped_nan,
            "phase_folded": pre.phase_folded,
            "used_period_days": pre.used_period_days,
            "used_t0_days": pre.used_t0_days,
            "warnings": pre.warnings,
            "global_view": {
                "time": [round(float(x), 5) for x in pre.global_time],
                "flux": [round(float(x), 5) for x in pre.global_view],
                "valid_mask": [int(x > 0.5) for x in pre.global_valid_mask],
                "attention": global_attn,
            },
            "local_view": {
                "phase": [round(float(x), 5) for x in pre.local_phase],
                "flux": [round(float(x), 5) for x in pre.local_view],
                "attention": local_attn,
            },
            "verdicts": verdicts,
            "timings_ms": {
                "parse_and_bin": round(parse_and_bin_ms, 2),
                "patchtst_onnx": round(pt_ms, 2),
                "resnet1d_onnx": round(r1_ms, 2),
                "total_inference_ms": round(parse_and_bin_ms + pt_ms + r1_ms, 2),
            },
        }
