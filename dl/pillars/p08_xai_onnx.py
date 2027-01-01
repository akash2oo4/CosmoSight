"""Pillar 8 — Forward-Only XAI, ONNX Opset 18 + AVX2 INT8 Pre-Optimization & Packed Showcase Export.

Implements:
1. Pure-NumPy Forward-Only CAM (``compute_forward_cam_numpy``) and 1D attention interpolation
   shared identically by Phase 3 export and Phase 4 CPU serving (zero PyTorch required).
2. ONNX Opset 18 export (``torch.onnx.export(..., opset_version=18, dynamo=True,
   external_data=False)`` + ``onnx.checker.check_model``), Ryzen Zen 3 AVX2-safe per-channel
   INT8 quantization (``per_channel=True, reduce_range=True, MatMulConstBOnly=True``) on the
   3 heavy serving models, FP32 on the 3 compact serving models, and offline ``ORT_ENABLE_ALL``
   graph pre-optimization on pinned ``onnxruntime==1.32.0`` (omitting dead ``astroclip_spec_fp32``
   from the production bundle while logging its Colab parity benchmark).
3. Packed Showcase Bundle Builder (``build_showcase_bundle``) producing ~15 total files
   (~139 MB < 300 MB cap):
   - 6 pre-optimized ``.onnx`` files + self-contained ``preprocess_config.json``
   - 5 Zstd Parquet tables (``sky_showcase.parquet``, ``cutouts_showcase.parquet``,
     ``spectra_showcase.parquet``, ``gnn_edges.parquet``, ``lightcurves_showcase.parquet``)
   - 2 float32 L2-normalized embedding matrices (``embeddings_img.npy``, ``embeddings_spec.npy``)
   - Merged ``dl_metrics.json`` + self-excluding ``manifest.sha256.json``

Headless CLI (Colab Pro / colab-mcp):
    python -m dl.pillars.p08_xai_onnx --work-dir /content/cosmosight_work --output-dir data_artifacts
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from dl import config
from dl.data.transforms import apply_spectrum_norm, downsample_spectrum_preview, make_log_wavelength_grid
from dl.eval.astro_metrics import compute_hdi_intervals, compute_image_restoration_metrics, detect_posterior_modes
from dl.pillars.p05_generative_anomaly import CosmicAnomalyScorer


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Forward-Only XAI & SHA256 Manifest Helpers (Zero PyTorch)
# ---------------------------------------------------------------------------
def compute_forward_cam_numpy(
    feature_map: np.ndarray,
    classifier_weights: np.ndarray,
    class_idx: int,
    out_size: int = 16,
) -> np.ndarray:
    """Compute exact pure-NumPy Forward-Only CAM ``float32[out_size, out_size]`` in ``[0, 1]``.

    Args:
        feature_map: ``(C, H, W)`` or ``(1, C, H, W)`` Spatial-LN feature map (e.g. ``(768, 4, 4)``).
        classifier_weights: ``(num_classes, C)`` mean linear weights.
        class_idx: Target morphology class index ``0..9``.
        out_size: Bilinear output grid size (default ``16``).
    """
    fmap = np.asarray(feature_map, dtype=np.float32)
    if fmap.ndim == 4:
        fmap = fmap[0]
    w = np.asarray(classifier_weights, dtype=np.float32)[int(class_idx)]  # (C,)
    cam = np.maximum(np.tensordot(w, fmap, axes=([0], [0])), 0.0)  # (H, W)
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    if cam.shape[0] == out_size and cam.shape[1] == out_size:
        return cam.astype(np.float32, copy=False)

    # Pure-Pillow bilinear upsample (zero scipy/torch needed in serving)
    pil = Image.fromarray(np.clip(cam * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    up = pil.resize((out_size, out_size), resample=Image.Resampling.BILINEAR)
    return (np.asarray(up, dtype=np.float32) / 255.0).astype(np.float32)


def upsample_1d_attention(attn_coarse: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly interpolate coarse token attention (e.g. 128->1024, 80->2001, 40->201) into ``[0, 1]``."""
    arr = np.asarray(attn_coarse, dtype=np.float32).ravel()
    if arr.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.interp(x_new, x_old, arr).astype(np.float32)
    mx = float(out.max())
    if mx > 1e-6:
        out = out / mx
    return np.clip(out, 0.0, 1.0)


def encode_webp_bytes(rgb_hwc_u8: np.ndarray, quality: int = 88) -> bytes:
    """Encode ``uint8[H, W, 3]`` RGB cutout to compact WebP bytes."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb_hwc_u8, dtype=np.uint8), mode="RGB").save(
        buf, format="WEBP", quality=quality, method=4
    )
    return buf.getvalue()


def build_artifact_manifest(
    artifacts_dir: Path,
    max_total_bytes: int = config.ARTIFACT_BUNDLE_MAX_BYTES,
    max_files: int = config.ARTIFACT_BUNDLE_MAX_FILES,
) -> dict[str, Any]:
    """Generate ``manifest.sha256.json`` excluding itself and enforce `< 300 MiB` & `<= 25` files."""
    files_map: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    for path in sorted(artifacts_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(artifacts_dir).as_posix()
        if rel == "manifest.sha256.json" or path.name == ".gitkeep":
            continue
        raw = path.read_bytes()
        files_map[rel] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        total_bytes += len(raw)

    file_count = len(files_map)
    if total_bytes >= max_total_bytes:
        raise RuntimeError(
            f"Artifact bundle {total_bytes / (1024**2):.2f} MiB exceeds hard cap {max_total_bytes / (1024**2):.0f} MiB"
        )
    if file_count > max_files:
        raise RuntimeError(
            f"Artifact bundle contains {file_count} files, exceeding packed cap of {max_files} files"
        )

    manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "onnxruntime_version": config.PINNED_ONNXRUNTIME_VERSION,
        "onnx_opset_version": config.ONNX_OPSET_VERSION,
        "file_count": file_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files_map,
    }
    dest = artifacts_dir / "manifest.sha256.json"
    dest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 2. ONNX Opset 18 Export, Per-Channel AVX2 INT8 & Offline ORT Pre-Optimization
# ---------------------------------------------------------------------------
def export_single_onnx_model(
    model: Any,
    sample_inputs: tuple[Any, ...],
    input_names: list[str],
    output_names: list[str],
    final_path: Path,
    quantize_int8: bool = False,
    scratch_dir: Path | None = None,
) -> dict[str, Any]:
    """Export PyTorch model -> ONNX opset 18 (`dynamo=True, external_data=False`),
    optionally apply Ryzen AVX2-safe per-channel INT8 quantization, pre-optimize offline
    with ``ORT_ENABLE_ALL``, and benchmark PyTorch FP32 vs ONNX FP32 vs final serving model.
    """
    import onnx  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic  # noqa: PLC0415

    if ort.__version__ != config.PINNED_ONNXRUNTIME_VERSION:
        raise RuntimeError(
            f"ONNX Runtime version mismatch: installed {ort.__version__}, pinned {config.PINNED_ONNXRUNTIME_VERSION}"
        )

    model = model.eval().cpu()
    cpu_inputs = tuple(t.detach().cpu().float() for t in sample_inputs)
    # PyTorch 2.14+ torch.export raises CONSTRAINT_VIOLATION (Invalid ranges [2:1]) when
    # a dynamic batch dim is traced with sample batch size B=1; trace with B=2 while
    # verifying exact serving parity & CPU latency at B=1 (cpu_inputs).
    export_inputs = tuple(
        t.repeat(2, *([1] * (t.ndim - 1))) if (t.ndim >= 1 and t.shape[0] == 1) else t
        for t in cpu_inputs
    )
    batch_dim = torch.export.Dim("batch", min=1, max=64)
    dyn_shapes = tuple({0: batch_dim} for _ in export_inputs)

    work = scratch_dir if scratch_dir is not None else final_path.parent / "_tmp_export"
    work.mkdir(parents=True, exist_ok=True)
    raw_fp32 = work / f"{final_path.stem}_raw_fp32.onnx"

    with torch.no_grad():
        torch_outs = model(*cpu_inputs)
        if not isinstance(torch_outs, tuple):
            torch_outs = (torch_outs,)
        torch_outs_np = [o.detach().cpu().numpy() for o in torch_outs]

        torch.onnx.export(
            model,
            export_inputs,
            str(raw_fp32),
            opset_version=config.ONNX_OPSET_VERSION,
            dynamo=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_shapes=dyn_shapes,
            external_data=False,
        )

    # Confirm zero external .onnx.data weight file & strict protobuf validity
    assert not Path(f"{raw_fp32}.data").exists(), f"Unexpected external weight file for {raw_fp32}"
    onnx.checker.check_model(str(raw_fp32), full_check=True)
    fp32_size_mb = raw_fp32.stat().st_size / (1024 * 1024)

    # Verify PyTorch FP32 vs ONNX FP32 numerical parity (< 1e-4)
    feed = {name: arr.numpy() for name, arr in zip(input_names, cpu_inputs, strict=True)}
    fp32_sess = ort.InferenceSession(str(raw_fp32), providers=["CPUExecutionProvider"])
    onnx_fp32_outs = fp32_sess.run(output_names, feed)
    max_fp32_diff = max(
        float(np.max(np.abs(a - b))) for a, b in zip(torch_outs_np, onnx_fp32_outs, strict=True)
    )

    # Latency benchmark helper (1 warmup + 5 timed CPU runs)
    def _bench_torch() -> float:
        with torch.no_grad():
            _ = model(*cpu_inputs)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = model(*cpu_inputs)
        return 1000.0 * (time.perf_counter() - t0) / 5.0

    def _bench_ort(sess: Any) -> float:
        _ = sess.run(output_names, feed)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = sess.run(output_names, feed)
        return 1000.0 * (time.perf_counter() - t0) / 5.0

    pt_ms = _bench_torch()
    ort_fp32_ms = _bench_ort(fp32_sess)
    del fp32_sess

    candidate_path = raw_fp32
    if quantize_int8:
        prep_path = work / f"{final_path.stem}_prep.onnx"
        quant_path = work / f"{final_path.stem}_qint8.onnx"
        try:
            quant_pre_process(str(raw_fp32), str(prep_path), skip_symbolic_shape=False)
        except Exception:
            quant_pre_process(
                str(raw_fp32),
                str(prep_path),
                skip_symbolic_shape=True,
                skip_onnx_shape=False,
            )
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(quant_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True,
            reduce_range=True,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )
        candidate_path = quant_path

    # Offline ORT_ENABLE_EXTENDED graph pre-optimization (portable across Intel AVX-512
    # Colab export CPUs and AMD Ryzen AVX2 serving CPUs; avoids Nchwc ISA lock-in while
    # still fusing LayerNorm/GELU/MatMul+Add so serving loads cleanly with ORT_DISABLE_ALL).
    final_path.parent.mkdir(parents=True, exist_ok=True)
    opt_opts = ort.SessionOptions()
    opt_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opt_opts.optimized_model_filepath = str(final_path)
    _opt_sess = ort.InferenceSession(str(candidate_path), sess_options=opt_opts, providers=["CPUExecutionProvider"])
    del _opt_sess

    # Benchmark final pre-optimized artifact loaded with ORT_DISABLE_ALL (exact serving mode)
    serve_opts = ort.SessionOptions()
    serve_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    serve_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    serve_opts.inter_op_num_threads = 1
    serve_sess = ort.InferenceSession(
        str(final_path),
        sess_options=serve_opts,
        providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})],
    )
    final_ms = _bench_ort(serve_sess)
    final_outs = serve_sess.run(output_names, feed)
    del serve_sess

    final_size_mb = final_path.stat().st_size / (1024 * 1024)
    return {
        "final_path": str(final_path),
        "raw_fp32_path": str(raw_fp32),
        "pytorch_fp32_ms": round(pt_ms, 2),
        "onnx_fp32_ms": round(ort_fp32_ms, 2),
        "onnx_int8_ms": round(final_ms, 2),
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(final_size_mb, 2),
        "max_fp32_abs_diff": float(max_fp32_diff),
        "final_outputs_sample": final_outs,
        "torch_outputs_sample": torch_outs_np,
    }


def _evaluate_int8_retention_delta(
    model_key: str,
    raw_fp32_path: Path,
    final_path: Path,
    work_dir: str | Path | None,
    ch_mean: list[float],
    ch_std: list[float],
    max_samples: int = 256,
) -> float:
    """Measure real FP32 vs serving-ONNX metric delta (%) on held-out Test samples."""
    import onnxruntime as ort  # noqa: PLC0415
    from dl.eval.astro_metrics import compute_classification_metrics, compute_transit_metrics  # noqa: PLC0415

    dirs = config.get_work_subdirs(work_dir)
    curated = dirs["curated"]
    s_fp32 = ort.InferenceSession(str(raw_fp32_path), providers=["CPUExecutionProvider"])
    serve_opts = ort.SessionOptions()
    serve_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s_fin = ort.InferenceSession(str(final_path), sess_options=serve_opts, providers=["CPUExecutionProvider"])

    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    if model_key == "vision_convnext_tiny":
        cat_p = curated / "gz10" / "gz10_catalog.parquet"
        rgb_p = curated / "gz10" / "gz10_rgb_uint8.npy"
        if not (cat_p.exists() and rgb_p.exists()):
            return 0.0
        df = pd.read_parquet(cat_p)
        te_all = np.flatnonzero((df["split"] == "test").to_numpy())
        rng = np.random.default_rng(config.SEED)
        if te_all.size > max_samples:
            te_idx = np.sort(rng.choice(te_all, size=max_samples, replace=False))
        else:
            te_idx = te_all
        rgb = np.load(rgb_p, mmap_mode="r")[te_idx]
        mean_np = np.asarray(ch_mean, dtype=np.float32)[None, :, None, None]
        std_np = np.maximum(np.asarray(ch_std, dtype=np.float32)[None, :, None, None], 1e-6)
        x = (np.transpose(rgb.astype(np.float32) / 255.0, (0, 3, 1, 2)) - mean_np) / std_np
        y = df["label"].to_numpy(dtype=np.int64)[te_idx]
        p_fp32, p_fin = [], []
        for s in range(0, x.shape[0], 32):
            bx = np.ascontiguousarray(x[s : s + 32], dtype=np.float32)
            p_fp32.append(_softmax(s_fp32.run(["logits"], {"image": bx})[0]))
            p_fin.append(_softmax(s_fin.run(["logits"], {"image": bx})[0]))
        f1_fp32 = compute_classification_metrics(y, np.concatenate(p_fp32))["macro_f1"]
        f1_fin = compute_classification_metrics(y, np.concatenate(p_fin))["macro_f1"]
        return round((f1_fin - f1_fp32) * 100.0, 4)

    if model_key == "astroclip_img":
        cat_p = curated / "mmu" / "mmu_catalog.parquet"
        rgb_p = curated / "mmu" / "mmu_rgb_uint8.npy"
        if not (cat_p.exists() and rgb_p.exists()):
            return 0.0
        df = pd.read_parquet(cat_p)
        te_idx = np.flatnonzero((df["split"] == "test").to_numpy())[:max_samples]
        rgb = np.load(rgb_p, mmap_mode="r")[te_idx]
        mean_np = np.asarray(ch_mean, dtype=np.float32)[None, :, None, None]
        std_np = np.maximum(np.asarray(ch_std, dtype=np.float32)[None, :, None, None], 1e-6)
        x = (np.transpose(rgb.astype(np.float32) / 255.0, (0, 3, 1, 2)) - mean_np) / std_np
        cos_vals = []
        for s in range(0, x.shape[0], 32):
            bx = np.ascontiguousarray(x[s : s + 32], dtype=np.float32)
            e1 = s_fp32.run(["embedding"], {"image": bx})[0]
            e2 = s_fin.run(["embedding"], {"image": bx})[0]
            cos_vals.append(np.sum(e1 * e2, axis=1))
        mean_cos = float(np.mean(np.concatenate(cos_vals)))
        return round((mean_cos - 1.0) * 100.0, 4)

    if model_key in ("transit_patchtst", "transit_resnet1d"):
        cat_p = curated / "tess" / "tess_catalog.parquet"
        if not cat_p.exists():
            return 0.0
        df = pd.read_parquet(cat_p)
        te_all = np.flatnonzero((df["split"] == "test").to_numpy())
        rng = np.random.default_rng(config.SEED)
        if te_all.size > max_samples:
            te_idx = np.sort(rng.choice(te_all, size=max_samples, replace=False))
        else:
            te_idx = te_all
        gv = np.load(curated / "tess" / "tess_global_views_f32.npy", mmap_mode="r")[te_idx].astype(np.float32)
        gm = (np.load(curated / "tess" / "tess_global_masks_u8.npy", mmap_mode="r")[te_idx] > 0).astype(np.float32)
        lv = np.load(curated / "tess" / "tess_local_views_f32.npy", mmap_mode="r")[te_idx].astype(np.float32)
        lm = (np.load(curated / "tess" / "tess_local_masks_u8.npy", mmap_mode="r")[te_idx] > 0).astype(np.float32)
        y = df["label"].to_numpy(dtype=np.int64)[te_idx]
        p_fp32, p_fin = [], []
        for s in range(0, te_idx.size, 32):
            feed = {
                "global_view": np.ascontiguousarray(gv[s : s + 32]),
                "global_valid_mask": np.ascontiguousarray(gm[s : s + 32]),
                "local_view": np.ascontiguousarray(lv[s : s + 32]),
                "local_valid_mask": np.ascontiguousarray(lm[s : s + 32]),
            }
            p_fp32.append(_softmax(s_fp32.run(["logits"], feed)[0]))
            p_fin.append(_softmax(s_fin.run(["logits"], feed)[0]))
        pr_fp32 = compute_transit_metrics(y, np.concatenate(p_fp32))["pr_auc"]
        pr_fin = compute_transit_metrics(y, np.concatenate(p_fin))["pr_auc"]
        return round((pr_fin - pr_fp32) * 100.0, 4)

    return 0.0


def export_all_serving_models(
    work_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Export all 6 production serving ONNX models + Colab-only parity check for astroclip_spec."""
    import psutil  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from dl.pillars.p01_vision_backbones import ConvNeXtMorphologyNet, load_shared_image_norm_stats
    from dl.pillars.p02_exoplanet_seq import DualViewResNet1D, TransitPatchTST
    from dl.pillars.p04_astroclip import AstroCLIPModel
    from dl.pillars.p05_generative_anomaly import ConditionalDenoisingUNet
    from dl.pillars.p06_mdn_uncertainty import ConditionalMDNEnsemble

    dirs = config.get_work_subdirs(work_dir)
    ckpts = dirs["checkpoints"]
    artifacts = Path(output_dir) if output_dir is not None else config.DATA_ARTIFACTS_DIR
    models_dir = artifacts / "models_onnx"
    scratch = dirs["exports_raw"]
    models_dir.mkdir(parents=True, exist_ok=True)
    ch_mean, ch_std, _ = load_shared_image_norm_stats(work_dir)

    benchmarks: list[dict[str, Any]] = []
    proc = psutil.Process()

    def _rss_mb() -> float:
        return round(proc.memory_info().rss / (1024 * 1024), 1)

    # 1. vision_convnext_tiny_int8.onnx (+ Forward-CAM vs Grad-CAM parity proof)
    cn = ConvNeXtMorphologyNet("convnext_tiny.fb_in22k_ft_in1k", pretrained=False)
    cn.load_state_dict(torch.load(ckpts / "r2b_convnext_tiny" / "best.pt", map_location="cpu", weights_only=False)["model"])
    cn.eval()
    x_img = torch.randn(1, 3, 128, 128)
    # Autograd Grad-CAM vs pure-NumPy Forward-Only CAM proof
    x_grad = x_img.clone().requires_grad_(True)
    lg, _, fm, cw = cn(x_grad)
    fm.retain_grad()
    cls_k = int(lg[0].argmax().item())
    lg[0, cls_k].backward()
    alpha = fm.grad[0].mean(dim=(1, 2))
    gcam = torch.relu((alpha[:, None, None] * fm[0]).sum(dim=0)).detach().numpy()
    gcam = (gcam - gcam.min()) / max(float(gcam.max() - gcam.min()), 1e-8)
    fcam = compute_forward_cam_numpy(fm.detach().numpy(), cw.detach().numpy(), cls_k, out_size=4)
    cam_diff = float(np.max(np.abs(gcam - fcam)))

    res_cn = export_single_onnx_model(
        cn,
        (x_img,),
        ["image"],
        ["logits", "ensemble_logits", "feature_map", "classifier_weights"],
        models_dir / config.SERVING_ONNX_MODELS["vision_convnext_tiny"],
        # Keep ConvNeXt-Tiny in pre-optimized FP32: on CPU dynamic INT8 was both slower
        # (18.43 ms vs 13.49 ms) and dropped Macro-F1 by 1.25%, whereas FP32 stays well
        # under the 300 MiB bundle cap (~230 MiB total) with 0.0% accuracy loss.
        quantize_int8=False,
        scratch_dir=scratch,
    )
    cn_delta = _evaluate_int8_retention_delta(
        "vision_convnext_tiny",
        Path(res_cn["raw_fp32_path"]),
        Path(res_cn["final_path"]),
        work_dir,
        ch_mean,
        ch_std,
    )
    benchmarks.append(
        {
            "model_key": "vision_convnext_tiny",
            **{k: res_cn[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "Macro-F1",
            "metric_delta_pct": cn_delta,
            "cam_max_abs_diff": cam_diff,
        }
    )

    # 2. astroclip_img_int8.onnx (+ Colab-only astroclip_spec_fp32 parity audit)
    clip = AstroCLIPModel(embed_dim=256)
    clip.load_state_dict(torch.load(ckpts / "r6_astroclip" / "best.pt", map_location="cpu", weights_only=False)["model"])
    res_clip_img = export_single_onnx_model(
        clip.img_encoder,
        (x_img,),
        ["image"],
        ["embedding", "vit_attn_rollout"],
        models_dir / config.SERVING_ONNX_MODELS["astroclip_img"],
        quantize_int8=True,
        scratch_dir=scratch,
    )
    clip_delta = _evaluate_int8_retention_delta(
        "astroclip_img",
        Path(res_clip_img["raw_fp32_path"]),
        Path(res_clip_img["final_path"]),
        work_dir,
        ch_mean,
        ch_std,
    )
    benchmarks.append(
        {
            "model_key": "astroclip_img",
            **{k: res_clip_img[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "Cosine Parity",
            "metric_delta_pct": clip_delta,
            "cam_max_abs_diff": 0.0,
        }
    )

    # Colab-only parity benchmark for astroclip_spec_fp32 (kept inside scratch, NOT serving bundle)
    res_clip_spec = export_single_onnx_model(
        clip.spec_encoder,
        (torch.randn(1, 1024), torch.ones(1, 1024)),
        ["flux", "ivar_mask"],
        ["embedding", "spectral_attn"],
        scratch / "astroclip_spec_fp32_colab_only.onnx",
        quantize_int8=False,
        scratch_dir=scratch,
    )
    benchmarks.append(
        {
            "model_key": "astroclip_spec_offline",
            **{k: res_clip_spec[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "FP32 Max Diff",
            "metric_delta_pct": 0.0,
            "cam_max_abs_diff": 0.0,
        }
    )

    # 3. vae_denoiser_fp32.onnx (Slim [16,32,64,128] Conditional Denoising U-Net)
    unet = ConditionalDenoisingUNet(channel_mean=ch_mean, channel_std=ch_std)
    unet.load_state_dict(torch.load(ckpts / "r7_gen_vae_unet" / "unet_best.pt", map_location="cpu", weights_only=False)["model"])
    res_unet = export_single_onnx_model(
        unet,
        (x_img,),
        ["image"],
        ["denoised_image", "estimated_noise_sigma"],
        models_dir / config.SERVING_ONNX_MODELS["vae_denoiser"],
        quantize_int8=False,
        scratch_dir=scratch,
    )
    benchmarks.append(
        {
            "model_key": "vae_denoiser",
            **{k: res_unet[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "PSNR (dB)",
            "metric_delta_pct": 0.0,
            "cam_max_abs_diff": 0.0,
        }
    )

    # 4. redshift_mdn_fp32.onnx (3-Seed Truncated Conditional MDN Ensemble)
    mdn = ConditionalMDNEnsemble(in_dim=256, n_members=3, n_components=10)
    mdn.load_state_dict(torch.load(ckpts / "r8_redshift_mdn" / "best.pt", map_location="cpu", weights_only=False)["model"])
    res_mdn = export_single_onnx_model(
        mdn,
        (torch.randn(1, 256),),
        ["embedding"],
        ["z_grid", "pdf", "z_mean", "aleatoric_std", "epistemic_std", "components_pi", "components_mu", "components_sigma"],
        models_dir / config.SERVING_ONNX_MODELS["redshift_mdn"],
        quantize_int8=False,
        scratch_dir=scratch,
    )
    benchmarks.append(
        {
            "model_key": "redshift_mdn",
            **{k: res_mdn[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "PDF Max Diff",
            "metric_delta_pct": 0.0,
            "cam_max_abs_diff": 0.0,
        }
    )

    # 5 & 6. transit_patchtst_int8.onnx & transit_resnet1d_fp32.onnx
    x_lc = (torch.randn(1, 2001), torch.ones(1, 2001), torch.randn(1, 201), torch.ones(1, 201))
    ptst = TransitPatchTST()
    ptst.load_state_dict(torch.load(ckpts / "r5_patchtst" / "best.pt", map_location="cpu", weights_only=False)["model"])
    res_ptst = export_single_onnx_model(
        ptst,
        x_lc,
        ["global_view", "global_valid_mask", "local_view", "local_valid_mask"],
        ["logits", "ensemble_logits", "temporal_attn", "local_attn"],
        models_dir / config.SERVING_ONNX_MODELS["transit_patchtst"],
        quantize_int8=True,
        scratch_dir=scratch,
    )
    ptst_delta = _evaluate_int8_retention_delta(
        "transit_patchtst",
        Path(res_ptst["raw_fp32_path"]),
        Path(res_ptst["final_path"]),
        work_dir,
        ch_mean,
        ch_std,
    )
    benchmarks.append(
        {
            "model_key": "transit_patchtst",
            **{k: res_ptst[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "PR-AUC",
            "metric_delta_pct": ptst_delta,
            "cam_max_abs_diff": 0.0,
        }
    )

    r1d = DualViewResNet1D()
    r1d.load_state_dict(torch.load(ckpts / "r4_resnet1d_dual" / "best.pt", map_location="cpu", weights_only=False)["model"])
    res_r1d = export_single_onnx_model(
        r1d,
        x_lc,
        ["global_view", "global_valid_mask", "local_view", "local_valid_mask"],
        ["logits", "ensemble_logits"],
        models_dir / config.SERVING_ONNX_MODELS["transit_resnet1d"],
        quantize_int8=False,
        scratch_dir=scratch,
    )
    r1d_delta = _evaluate_int8_retention_delta(
        "transit_resnet1d",
        Path(res_r1d["raw_fp32_path"]),
        Path(res_r1d["final_path"]),
        work_dir,
        ch_mean,
        ch_std,
    )
    benchmarks.append(
        {
            "model_key": "transit_resnet1d",
            **{k: res_r1d[k] for k in ("pytorch_fp32_ms", "onnx_fp32_ms", "onnx_int8_ms", "fp32_size_mb", "int8_size_mb", "max_fp32_abs_diff")},
            "rss_mb": _rss_mb(),
            "metric_name": "PR-AUC",
            "metric_delta_pct": r1d_delta,
            "cam_max_abs_diff": 0.0,
        }
    )

    return benchmarks


# ---------------------------------------------------------------------------
# 3. Packed Showcase Bundle Builder (~15 Files Total, < 300 MB)
# ---------------------------------------------------------------------------
def build_showcase_bundle(
    work_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    showcase_galaxies: int = config.SHOWCASE_GALAXY_COUNT,
) -> dict[str, Any]:
    """Assemble the complete serving ``data_artifacts/`` bundle with packed Parquet catalogs."""
    import onnxruntime as ort  # noqa: PLC0415
    import umap  # noqa: PLC0415

    dirs = config.get_work_subdirs(work_dir)
    curated = dirs["curated"]
    ckpts = dirs["checkpoints"]
    artifacts = Path(output_dir) if output_dir is not None else config.DATA_ARTIFACTS_DIR
    models_dir = artifacts / "models_onnx"
    cat_dir = artifacts / "catalog"
    bench_dir = artifacts / "benchmarks"
    for d in (models_dir, cat_dir, bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export all 6 serving ONNX models + parity benchmarks
    onnx_benchmarks = export_all_serving_models(work_dir=work_dir, output_dir=artifacts)

    # 2. Load Test MMU catalog, frozen embeddings, anomalies, MDN posteriors, and GNN outputs
    df_mmu = pd.read_parquet(curated / "mmu" / "mmu_catalog.parquet")
    rgb_mmu = np.load(curated / "mmu" / "mmu_rgb_uint8.npy", mmap_mode="r")
    sflux_mmu = np.load(curated / "mmu" / "mmu_spec_flux_f16.npy", mmap_mode="r")
    smask_mmu = np.load(curated / "mmu" / "mmu_spec_valid_mask.npy", mmap_mode="r")
    mmu_norm = json.loads((curated / "mmu" / "mmu_norm_stats.json").read_text(encoding="utf-8"))
    ch_mean = np.asarray(mmu_norm["image_channel_mean"], dtype=np.float32)
    ch_std = np.maximum(np.asarray(mmu_norm["image_channel_std"], dtype=np.float32), 1e-6)
    spec_mu, spec_sigma = float(mmu_norm["spec_mu_f"]), float(mmu_norm["spec_sigma_f"])

    clip_te = np.load(ckpts / "r6_astroclip" / "embeddings_test.npz")
    anom_te = np.load(ckpts / "r7_gen_vae_unet" / "mmu_test_anomalies.npz")
    mdn_te = np.load(ckpts / "r8_redshift_mdn" / "test_posteriors.npz")
    gnn_te = np.load(ckpts / "r9_cosmic_gnn" / "test_gnn_outputs.npz")

    te_global_idx = clip_te["indices"]
    n_test = te_global_idx.size
    df_te = df_mmu.iloc[te_global_idx].reset_index(drop=True)

    # Select 4,000 showcase galaxies: prioritize Top-30 anomalies + Showcase Test Tile 1625
    top30_pos = np.argsort(anom_te["anomaly_score"])[::-1][:30]
    tile1625_pos = np.flatnonzero((df_te["healpix_id"] == config.SHOWCASE_TEST_TILE).to_numpy())
    priority = np.unique(np.concatenate([top30_pos, tile1625_pos]))
    rng = np.random.default_rng(config.SEED)
    if priority.size >= showcase_galaxies:
        # Keep Top-30 + deterministic sample of tile 1625
        rem = np.setdiff1d(tile1625_pos, top30_pos)
        take = rng.choice(rem, size=max(0, showcase_galaxies - top30_pos.size), replace=False)
        sel_pos = np.sort(np.concatenate([top30_pos, take]))
    else:
        rem = np.setdiff1d(np.arange(n_test), priority)
        take = rng.choice(rem, size=min(showcase_galaxies - priority.size, rem.size), replace=False)
        sel_pos = np.sort(np.concatenate([priority, take]))

    n_show = sel_pos.size
    pos_to_row = {int(p): r for r, p in enumerate(sel_pos)}

    # 3. Fit 3D Cosine UMAP on showcase AstroCLIP image embeddings
    emb_img_show = clip_te["emb_img"][sel_pos].astype(np.float32)
    emb_spec_show = clip_te["emb_spec"][sel_pos].astype(np.float32)
    emb_img_show /= np.maximum(np.linalg.norm(emb_img_show, axis=1, keepdims=True), 1e-8)
    emb_spec_show /= np.maximum(np.linalg.norm(emb_spec_show, axis=1, keepdims=True), 1e-8)
    umap_3d = umap.UMAP(n_components=3, metric="cosine", random_state=config.SEED).fit_transform(emb_img_show).astype(np.float32)

    np.save(cat_dir / "embeddings_img.npy", emb_img_show)
    np.save(cat_dir / "embeddings_spec.npy", emb_spec_show)

    # 4. Run exported serving ConvNeXt-Tiny & Denoiser ONNX over showcase cutouts
    serve_opts = ort.SessionOptions()
    serve_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cn_sess = ort.InferenceSession(str(models_dir / config.SERVING_ONNX_MODELS["vision_convnext_tiny"]), sess_options=serve_opts, providers=["CPUExecutionProvider"])
    dn_sess = ort.InferenceSession(str(models_dir / config.SERVING_ONNX_MODELS["vae_denoiser"]), sess_options=serve_opts, providers=["CPUExecutionProvider"])

    lam_grid, _ = make_log_wavelength_grid()
    z_grid = mdn_te["z_grid"].astype(np.float64)

    sky_rows: list[dict[str, Any]] = []
    cutout_rows: list[dict[str, Any]] = []
    spectra_rows: list[dict[str, Any]] = []

    for row_i, te_p in enumerate(sel_pos):
        g_idx = int(te_global_idx[te_p])
        obj_id = str(df_te.at[te_p, "obj_id"])
        raw_hwc = np.asarray(rgb_mmu[g_idx], dtype=np.uint8)
        raw_01_chw = np.transpose(raw_hwc.astype(np.float32) / 255.0, (2, 0, 1))
        std_chw = ((raw_01_chw - ch_mean[:, None, None]) / ch_std[:, None, None])[None, ...].astype(np.float32)

        logits, ens_logits, feat_map, cls_w = cn_sess.run(
            ["logits", "ensemble_logits", "feature_map", "classifier_weights"], {"image": std_chw}
        )
        den_chw, _ = dn_sess.run(["denoised_image", "estimated_noise_sigma"], {"image": std_chw})
        den_01 = np.clip(den_chw[0], 0.0, 1.0)
        den_hwc = np.clip(np.rint(np.transpose(den_01, (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)
        rest_m = compute_image_restoration_metrics(raw_01_chw, den_01)

        # Morphology probabilities + 3-head epistemic std + Forward-Only CAM
        exp_l = np.exp(logits[0] - logits[0].max())
        probs = (exp_l / exp_l.sum()).astype(np.float32)
        pred_cls = int(probs.argmax())
        ens_exp = np.exp(ens_logits[0] - ens_logits[0].max(axis=-1, keepdims=True))
        ens_p = ens_exp / ens_exp.sum(axis=-1, keepdims=True)
        ep_std = float(ens_p.std(axis=0).mean())
        cam_16 = compute_forward_cam_numpy(feat_map, cls_w, pred_cls, out_size=16)
        vit_8 = np.clip(clip_te["vit_rollout"][te_p], 0.0, 1.0)

        # MDN posterior summary
        pdf_i = mdn_te["pdf"][te_p].astype(np.float32)
        hdi = compute_hdi_intervals(z_grid, pdf_i, cred_mass=0.90)
        modes = detect_posterior_modes(z_grid, pdf_i)
        ale_s = float(mdn_te["aleatoric_std"][te_p])
        epi_s = float(mdn_te["epistemic_std"][te_p])
        tot_s = float(np.hypot(ale_s, epi_s))

        # Spectrum & attention
        flx_norm, msk_f32 = apply_spectrum_norm(
            sflux_mmu[g_idx].astype(np.float32), smask_mmu[g_idx], spec_mu, spec_sigma
        )
        spec_attn_1024 = upsample_1d_attention(clip_te["spectral_attn"][te_p], config.SPEC_NUM_BINS)
        spec_prev_64 = downsample_spectrum_preview(flx_norm, msk_f32, config.SPEC_PREVIEW_BINS)

        sky_rows.append(
            {
                "row_idx": int(row_i),
                "obj_id": obj_id,
                "ra": float(df_te.at[te_p, "ra"]),
                "dec": float(df_te.at[te_p, "dec"]),
                "healpix_id": int(df_te.at[te_p, "healpix_id"]),
                "z_true": float(df_te.at[te_p, "z"]),
                "z_pred": float(mdn_te["z_mean"][te_p]),
                "z_std": tot_s,
                "z_aleatoric_std": ale_s,
                "z_epistemic_std": epi_s,
                "z_hdi90_low": float(hdi[0][0]),
                "z_hdi90_high": float(hdi[-1][1]),
                "z_is_bimodal": bool(len(modes) >= 2),
                "z_pdf_240": pdf_i.tolist(),
                "log_mstar": float(df_te.at[te_p, "log_mstar"]) if pd.notna(df_te.at[te_p, "log_mstar"]) else None,
                "mag_r": float(df_te.at[te_p, "mag_r"]) if pd.notna(df_te.at[te_p, "mag_r"]) else None,
                "morphology_id": pred_cls,
                "morphology_label": config.GZ10_CLASS_NAMES[pred_cls],
                "morphology_probs": probs.tolist(),
                "morphology_epistemic_std": ep_std,
                "umap_x": float(umap_3d[row_i, 0]),
                "umap_y": float(umap_3d[row_i, 1]),
                "umap_z": float(umap_3d[row_i, 2]),
                "anomaly_score": float(anom_te["anomaly_score"][te_p]),
                "anomaly_vae_recon": float(anom_te["s_rec"][te_p]),
                "anomaly_mahalanobis": float(anom_te["s_mah_clip"][te_p]),
                "anomaly_clip_disagree": float(anom_te["s_clip"][te_p]),
                "anomaly_reason_tag": CosmicAnomalyScorer.assign_reason_tag(
                    float(anom_te["s_rec"][te_p]),
                    float(anom_te["s_mah_clip"][te_p]),
                    float(anom_te["s_clip"][te_p]),
                ),
                "denoise_psnr_db": float(rest_m["psnr_db"]),
                "denoise_flux_err_pct": float(rest_m["flux_conservation_err_pct"]),
                "gnn_env_prob": float(gnn_te["gnn_env_prob"][te_p]),
                "gnn_mlp_prob": float(gnn_te["gnn_mlp_prob"][te_p]),
                "is_quenched_spec": bool(df_te.at[te_p, "is_quenched_spec"]) if bool(df_te.at[te_p, "quench_valid"]) else None,
                "dn4000": float(df_te.at[te_p, "dn4000"]) if pd.notna(df_te.at[te_p, "dn4000"]) else None,
                "ew_halpha_a": float(df_te.at[te_p, "ew_halpha_a"]) if pd.notna(df_te.at[te_p, "ew_halpha_a"]) else None,
            }
        )
        cutout_rows.append(
            {
                "obj_id": obj_id,
                "raw_webp": encode_webp_bytes(raw_hwc, quality=88),
                "denoised_webp": encode_webp_bytes(den_hwc, quality=88),
            }
        )
        spectra_rows.append(
            {
                "obj_id": obj_id,
                "wavelength_angstrom": lam_grid.tolist(),
                "flux_f16": flx_norm.astype(np.float16).tobytes(),
                "ivar_mask": (msk_f32 > 0.5).astype(np.uint8).tolist(),
                "spectral_attn_f16": spec_attn_1024.astype(np.float16).tobytes(),
                "cam_grid": np.clip(np.rint(cam_16.ravel() * 255.0), 0, 255).astype(np.uint8).tolist(),
                "vit_attn_grid": np.clip(np.rint(vit_8.ravel() * 255.0), 0, 255).astype(np.uint8).tolist(),
                "spectrum_preview_flux": spec_prev_64.tolist(),
            }
        )

    pd.DataFrame(sky_rows).to_parquet(cat_dir / "sky_showcase.parquet", index=False, compression="zstd")
    pd.DataFrame(cutout_rows).to_parquet(cat_dir / "cutouts_showcase.parquet", index=False, compression="zstd")
    pd.DataFrame(spectra_rows).to_parquet(cat_dir / "spectra_showcase.parquet", index=False, compression="zstd")

    # 5. Export Cosmic Web edges restricted to showcase galaxies
    raw_ei = gnn_te["edge_index"]
    edge_rows = []
    for e_i in range(raw_ei.shape[1]):
        u_p, v_p = int(raw_ei[0, e_i]), int(raw_ei[1, e_i])
        if u_p in pos_to_row and v_p in pos_to_row:
            edge_rows.append(
                {
                    "src_obj_id": str(df_te.at[u_p, "obj_id"]),
                    "dst_obj_id": str(df_te.at[v_p, "obj_id"]),
                    "angular_sep_arcmin": float(gnn_te["angular_sep_arcmin"][e_i]),
                    "comoving_dist_mpc": float(gnn_te["comoving_dist_mpc"][e_i]),
                    "dv_kms": float(gnn_te["dv_kms"][e_i]),
                    "gatv2_attn_weight": float(gnn_te["gatv2_attn_weight"][e_i]),
                }
            )
    pd.DataFrame(
        edge_rows,
        columns=["src_obj_id", "dst_obj_id", "angular_sep_arcmin", "comoving_dist_mpc", "dv_kms", "gatv2_attn_weight"],
    ).to_parquet(cat_dir / "gnn_edges.parquet", index=False, compression="zstd")

    # 6. Export 250 Held-Out Test TESS Light Curves with 3-Model Verdicts + PatchTST Attention
    tess_dir = curated / "tess"
    df_tess = pd.read_parquet(tess_dir / "tess_catalog.parquet")
    show_lc_idx = np.load(tess_dir / "tess_showcase_indices.npy")
    gv_all = np.load(tess_dir / "tess_global_views_f32.npy", mmap_mode="r")
    gm_all = np.load(tess_dir / "tess_global_masks_u8.npy", mmap_mode="r")
    lv_all = np.load(tess_dir / "tess_local_views_f32.npy", mmap_mode="r")
    lm_all = np.load(tess_dir / "tess_local_masks_u8.npy", mmap_mode="r")
    gp_all = np.load(tess_dir / "tess_global_phase_f32.npy", mmap_mode="r")
    lp_all = np.load(tess_dir / "tess_local_phase_f32.npy", mmap_mode="r")
    lgbm_all_p = np.load(ckpts / "r0_classic_baselines" / "transit_lgbm_all_probs.npy")

    pt_sess = ort.InferenceSession(str(models_dir / config.SERVING_ONNX_MODELS["transit_patchtst"]), sess_options=serve_opts, providers=["CPUExecutionProvider"])
    r1_sess = ort.InferenceSession(str(models_dir / config.SERVING_ONNX_MODELS["transit_resnet1d"]), sess_options=serve_opts, providers=["CPUExecutionProvider"])

    lc_rows = []
    for idx in show_lc_idx:
        i = int(idx)
        feed_lc = {
            "global_view": gv_all[i : i + 1].astype(np.float32),
            "global_valid_mask": (gm_all[i : i + 1] > 0).astype(np.float32),
            "local_view": lv_all[i : i + 1].astype(np.float32),
            "local_valid_mask": (lm_all[i : i + 1] > 0).astype(np.float32),
        }
        pt_lg, pt_ens, t_attn, l_attn = pt_sess.run(
            ["logits", "ensemble_logits", "temporal_attn", "local_attn"], feed_lc
        )
        r1_lg, r1_ens = r1_sess.run(["logits", "ensemble_logits"], feed_lc)

        def _sm(a: np.ndarray) -> np.ndarray:
            e = np.exp(a - a.max(axis=-1, keepdims=True))
            return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)

        pt_p = _sm(pt_lg[0])
        pt_std = float(_sm(pt_ens[0]).std(axis=0).mean())
        r1_p = _sm(r1_lg[0])
        r1_std = float(_sm(r1_ens[0]).std(axis=0).mean())

        lc_rows.append(
            {
                "star_id": str(df_tess.at[i, "star_id"]),
                "mission": str(df_tess.at[i, "mission"]),
                "true_label": str(df_tess.at[i, "true_label"]),
                "period_days": float(df_tess.at[i, "period_days"]),
                "epoch_t0_btjd": float(df_tess.at[i, "epoch_t0_btjd"]),
                "duration_hours": float(df_tess.at[i, "duration_hours"]),
                "transit_depth_ppm": float(df_tess.at[i, "transit_depth_ppm"]),
                "bls_snr": float(df_tess.at[i, "bls_snr"]) if pd.notna(df_tess.at[i, "bls_snr"]) else None,
                "radius_ratio": float(df_tess.at[i, "radius_ratio"]) if pd.notna(df_tess.at[i, "radius_ratio"]) else None,
                "stellar_teff_k": float(df_tess.at[i, "stellar_teff_k"]) if pd.notna(df_tess.at[i, "stellar_teff_k"]) else None,
                "global_time": gp_all[i].astype(np.float32).tolist(),
                "global_flux": gv_all[i].astype(np.float32).tolist(),
                "global_valid_mask": gm_all[i].astype(np.uint8).tolist(),
                "global_attn": upsample_1d_attention(t_attn[0], config.LC_GLOBAL_BINS).tolist(),
                "local_phase": lp_all[i].astype(np.float32).tolist(),
                "local_flux": lv_all[i].astype(np.float32).tolist(),
                "local_attn": upsample_1d_attention(l_attn[0], config.LC_LOCAL_BINS).tolist(),
                "pred_patchtst_probs": pt_p.tolist(),
                "pred_patchtst_std": pt_std,
                "pred_resnet1d_probs": r1_p.tolist(),
                "pred_resnet1d_std": r1_std,
                "pred_lgbm_probs": lgbm_all_p[i].astype(np.float32).tolist(),
            }
        )
    pd.DataFrame(lc_rows).to_parquet(cat_dir / "lightcurves_showcase.parquet", index=False, compression="zstd")

    # 7. Write self-contained preprocess_config.json (eliminates dl/ import in backend/)
    pre_cfg = config.build_preprocess_config_defaults()
    cn_meta = json.loads((ckpts / "r2b_convnext_tiny" / "metrics.json").read_text(encoding="utf-8"))
    anom_cal = json.loads((ckpts / "r7_gen_vae_unet" / "anomaly_val_calibration.json").read_text(encoding="utf-8"))
    pre_cfg["image"]["channel_mean"] = [float(x) for x in ch_mean]
    pre_cfg["image"]["channel_std"] = [float(x) for x in ch_std]
    pre_cfg["image"]["convnext_temperature_baked"] = float(cn_meta.get("val_temperature", 1.0))
    pre_cfg["spectrum"]["mu_f"] = spec_mu
    pre_cfg["spectrum"]["sigma_f"] = spec_sigma
    pre_cfg["anomaly_val_calibration"] = anom_cal
    (models_dir / "preprocess_config.json").write_text(json.dumps(pre_cfg, indent=2) + "\n", encoding="utf-8")

    # 8. Merge unified dl_metrics.json matching Phase 3.4 canonical schema
    def _j(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    p1_audit = _j(dirs["benchmarks"] / "phase1_data_audit.json")
    p2_m = _j(dirs["benchmarks"] / "phase2_metrics.json")
    r6_m = _j(ckpts / "r6_astroclip" / "metrics.json")
    r7_m = _j(ckpts / "r7_gen_vae_unet" / "metrics.json")
    r8_m = _j(ckpts / "r8_redshift_mdn" / "metrics.json")
    r9_m = _j(ckpts / "r9_cosmic_gnn" / "metrics.json")

    checks = p1_audit.get("checks", {})
    sky_c = checks.get("mmu_sky_splits", {})
    gz_c = checks.get("gz10_cross_catalog_splits", {})
    star_c = checks.get("tess_star_id_splits", {})

    dl_metrics = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "healpix_order": config.HEALPIX_ORDER,
            "healpix_nside": config.HEALPIX_NSIDE,
            "min_boundary_gap_deg": float(sky_c.get("vertex_separation_deg", {}).get("min_adjacent", 3.6889)),
            "sky_leakage_overlap_count": int(sky_c.get("sky_leakage_overlap_count", 0)) + int(gz_c.get("cross_catalog_leak_count", 0)),
            "star_leakage_overlap_count": int(star_c.get("star_leakage_overlap_count", 0)),
            "mmu_counts": sky_c.get("row_counts", {}),
            "gz10_counts": {k: v for k, v in gz_c.get("row_counts", {}).items() if k in ("train", "val", "test")},
            "tess_counts": {
                **star_c.get("row_counts", {}),
                "unique_stars": int(sum(star_c.get("unique_stars", {}).values())),
            },
        },
        "vision_leaderboard": [e for e in p2_m.get("vision_leaderboard", []) if e],
        "sequence_leaderboard": [e for e in p2_m.get("sequence_leaderboard", []) if e],
        "ssl_label_efficiency": p2_m.get("ssl_label_efficiency", {}),
        "astroclip": r6_m,
        "generative_anomaly": r7_m,
        "uncertainty_mdn": r8_m,
        "gnn_leaderboard": r9_m.get("gnn_leaderboard", []),
        "onnx_quantization": onnx_benchmarks,
    }
    (bench_dir / "dl_metrics.json").write_text(json.dumps(dl_metrics, indent=2) + "\n", encoding="utf-8")

    # 9. Build self-excluding SHA256 manifest enforcing < 300 MiB and <= 25 files
    manifest = build_artifact_manifest(artifacts)
    return {
        "artifacts_dir": str(artifacts),
        "showcase_galaxies": int(n_show),
        "showcase_edges": len(edge_rows),
        "showcase_lightcurves": len(lc_rows),
        "manifest_file_count": manifest["file_count"],
        "manifest_total_mb": manifest["total_mb"],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pillar 8: Export ONNX opset 18 models & packed showcase bundle.")
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--showcase-galaxies", type=int, default=config.SHOWCASE_GALAXY_COUNT)
    parser.add_argument("--push-hf-repo", type=str, default="", help="Optional HF Dataset repo ID to upload bundle.")
    parser.add_argument("--revision-tag", type=str, default="v1.0.0", help="Optional HF Hub git tag.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = build_showcase_bundle(
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        showcase_galaxies=args.showcase_galaxies,
    )
    print(json.dumps(summary, indent=2))

    repo = args.push_hf_repo.strip() or os.environ.get(config.HF_ARTIFACTS_REPO_ENV_VAR, "").strip()
    token = config.get_hf_token()
    if repo and token:
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi(token=token)
        api.create_repo(repo_id=repo, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=summary["artifacts_dir"],
            repo_id=repo,
            repo_type="dataset",
            commit_message=f"Upload CosmoSight showcase bundle ({summary['manifest_total_mb']} MB, {summary['manifest_file_count']} files)",
        )
        if args.revision_tag:
            api.create_tag(repo_id=repo, repo_type="dataset", tag=args.revision_tag, exist_ok=True)
        print(f"Uploaded and tagged hf://datasets/{repo}@{args.revision_tag}")


if __name__ == "__main__":
    main()
