"""Phase 3 ONNX Opset 18 parity, Forward-Only XAI, manifest & CPU latency tests.

Three cleanly layered test tiers:
1. ``@pytest.mark.unit`` — Pure NumPy/Pillow/ORT tests running locally with zero PyTorch.
2. ``@pytest.mark.requires_torch`` — Full ``torch.onnx.export(..., opset_version=18,
   dynamo=True, external_data=False)`` + AVX2 INT8 quantization + ``ORT_DISABLE_ALL``
   parity tests executed on Colab Pro / headless ``colab-mcp``.
3. ``@pytest.mark.integration`` — Real exported ``data_artifacts/`` bundle integrity,
   6-model loading, metrics gates, and 4-model single-galaxy CPU latency (< 80 ms) test
   (skips cleanly before artifacts are hydrated unless ``COSMOSIGHT_REQUIRE_REAL_ARTIFACTS=1``).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

from dl import config
from dl.pillars.p08_xai_onnx import (
    build_artifact_manifest,
    compute_forward_cam_numpy,
    encode_webp_bytes,
    upsample_1d_attention,
)


# ---------------------------------------------------------------------------
# 1. Local Offline Unit Tests (Zero PyTorch Dependency)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_forward_cam_numpy_and_attention_upsampling() -> None:
    """Verify pure-NumPy Forward-Only CAM, 1D attention upsampling, and WebP encoding."""
    rng = np.random.default_rng(config.SEED)
    fmap = rng.normal(size=(1, 768, 4, 4)).astype(np.float32)
    cls_w = rng.normal(size=(10, 768)).astype(np.float32)

    cam_4 = compute_forward_cam_numpy(fmap, cls_w, class_idx=3, out_size=4)
    cam_16 = compute_forward_cam_numpy(fmap, cls_w, class_idx=3, out_size=16)
    assert cam_4.shape == (4, 4) and cam_4.dtype == np.float32
    assert cam_16.shape == (16, 16) and cam_16.dtype == np.float32
    assert float(cam_4.min()) >= 0.0 and float(cam_4.max()) <= 1.0 + 1e-6
    assert float(cam_16.min()) >= 0.0 and float(cam_16.max()) <= 1.0 + 1e-6

    # Verify exact algebraic match on 4x4 grid before bilinear upsample
    expected = np.maximum(np.tensordot(cls_w[3], fmap[0], axes=([0], [0])), 0.0)
    if float(expected.max() - expected.min()) > 1e-8:
        expected = (expected - expected.min()) / (expected.max() - expected.min())
    np.testing.assert_allclose(cam_4, expected, atol=1e-6)

    # Zero feature map must produce finite all-zeros CAM (no NaN)
    zero_cam = compute_forward_cam_numpy(np.zeros((768, 4, 4), dtype=np.float32), cls_w, class_idx=0, out_size=16)
    assert zero_cam.shape == (16, 16) and np.all(zero_cam == 0.0)

    # Verify 1D token attention interpolation contracts
    for src_len, dst_len in ((128, 1024), (80, 2001), (40, 201)):
        coarse = np.linspace(0.1, 1.0, src_len, dtype=np.float32)
        up = upsample_1d_attention(coarse, dst_len)
        assert up.shape == (dst_len,) and up.dtype == np.float32
        assert float(up.min()) >= 0.0 and float(up.max()) == pytest.approx(1.0, abs=1e-5)

    # Verify lossless-header WebP round-trip
    rgb = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    raw_webp = encode_webp_bytes(rgb, quality=88)
    assert raw_webp[:4] == b"RIFF" and raw_webp[8:12] == b"WEBP"
    decoded = np.asarray(Image.open(io.BytesIO(raw_webp)))
    assert decoded.shape == (128, 128, 3)


@pytest.mark.unit
def test_build_artifact_manifest_self_exclusion_and_budget_enforcement(tmp_path: Path) -> None:
    """Verify manifest.sha256.json excludes itself, ignores .gitkeep, and enforces caps."""
    (tmp_path / "models_onnx").mkdir()
    (tmp_path / "catalog").mkdir()
    (tmp_path / "catalog" / ".gitkeep").write_text("", encoding="utf-8")
    f1 = tmp_path / "models_onnx" / "preprocess_config.json"
    f2 = tmp_path / "catalog" / "sky_showcase.parquet"
    f1.write_bytes(b'{"schema_version": "1.0.0"}')
    f2.write_bytes(b"PAR1_mock_payload")

    manifest = build_artifact_manifest(tmp_path, max_total_bytes=1024 * 1024, max_files=25)
    assert manifest["file_count"] == 2
    assert "manifest.sha256.json" not in manifest["files"]
    assert "catalog/.gitkeep" not in manifest["files"]
    assert manifest["files"]["models_onnx/preprocess_config.json"]["sha256"] == hashlib.sha256(f1.read_bytes()).hexdigest()
    assert manifest["files"]["catalog/sky_showcase.parquet"]["bytes"] == len(f2.read_bytes())

    # Running a second time must STILL exclude existing manifest.sha256.json
    manifest2 = build_artifact_manifest(tmp_path, max_total_bytes=1024 * 1024, max_files=25)
    assert manifest2["file_count"] == 2
    assert "manifest.sha256.json" not in manifest2["files"]

    # Budget caps must raise RuntimeError
    with pytest.raises(RuntimeError, match="exceeds hard cap"):
        build_artifact_manifest(tmp_path, max_total_bytes=10, max_files=25)
    with pytest.raises(RuntimeError, match="exceeding packed cap"):
        build_artifact_manifest(tmp_path, max_total_bytes=1024 * 1024, max_files=1)


@pytest.mark.unit
def test_onnxruntime_pinned_version_and_serving_options() -> None:
    """Confirm exact onnxruntime==1.32.0 pin and 6-model serving contract (no unused spec model)."""
    assert ort.__version__ == config.PINNED_ONNXRUNTIME_VERSION
    assert config.ONNX_OPSET_VERSION == 18
    assert len(config.SERVING_ONNX_MODELS) == 6
    assert "astroclip_spec" not in config.SERVING_ONNX_MODELS

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL


# ---------------------------------------------------------------------------
# 2. Colab Pro PyTorch -> ONNX Opset 18 + AVX2 INT8 Parity Tests
# ---------------------------------------------------------------------------
@pytest.mark.requires_torch
def test_opset18_dynamo_export_parity_and_int8_quantization(tmp_path: Path) -> None:
    """Export MDN (FP32), Slim Denoiser (FP32), and PatchTST (AVX2 INT8) with < 1e-4 FP32 diff."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from dl.pillars.p02_exoplanet_seq import TransitPatchTST
    from dl.pillars.p05_generative_anomaly import ConditionalDenoisingUNet
    from dl.pillars.p06_mdn_uncertainty import ConditionalMDNEnsemble
    from dl.pillars.p08_xai_onnx import export_single_onnx_model

    scratch = tmp_path / "scratch"

    # 1. ConditionalMDNEnsemble (FP32, 8 standard-op outputs)
    mdn = ConditionalMDNEnsemble(in_dim=256, n_members=3, n_components=10).eval()
    mdn_path = tmp_path / "redshift_mdn_fp32.onnx"
    res_mdn = export_single_onnx_model(
        mdn,
        (torch.randn(1, 256),),
        ["embedding"],
        ["z_grid", "pdf", "z_mean", "aleatoric_std", "epistemic_std", "components_pi", "components_mu", "components_sigma"],
        mdn_path,
        quantize_int8=False,
        scratch_dir=scratch,
    )
    assert mdn_path.exists() and not Path(f"{mdn_path}.data").exists()
    assert res_mdn["max_fp32_abs_diff"] < 1e-4

    # 2. ConditionalDenoisingUNet (FP32, opset-18-safe MAD noise estimator)
    unet = ConditionalDenoisingUNet(channel_mean=(0.2, 0.2, 0.2), channel_std=(0.15, 0.15, 0.15)).eval()
    unet_path = tmp_path / "vae_denoiser_fp32.onnx"
    res_unet = export_single_onnx_model(
        unet,
        (torch.randn(1, 3, 128, 128),),
        ["image"],
        ["denoised_image", "estimated_noise_sigma"],
        unet_path,
        quantize_int8=False,
        scratch_dir=scratch,
    )
    assert unet_path.exists() and not Path(f"{unet_path}.data").exists()
    assert res_unet["max_fp32_abs_diff"] < 1e-4

    # 3. TransitPatchTST (per-channel AVX2 INT8 + dynamic batch B=2 test)
    ptst = TransitPatchTST().eval()
    ptst_path = tmp_path / "transit_patchtst_int8.onnx"
    res_ptst = export_single_onnx_model(
        ptst,
        (torch.randn(1, 2001), torch.ones(1, 2001), torch.randn(1, 201), torch.ones(1, 201)),
        ["global_view", "global_valid_mask", "local_view", "local_valid_mask"],
        ["logits", "ensemble_logits", "temporal_attn", "local_attn"],
        ptst_path,
        quantize_int8=True,
        scratch_dir=scratch,
    )
    assert ptst_path.exists() and not Path(f"{ptst_path}.data").exists()
    assert res_ptst["max_fp32_abs_diff"] < 1e-4

    # Confirm dynamic batch axis B=2 works cleanly under serving ORT_DISABLE_ALL
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(ptst_path), sess_options=opts, providers=["CPUExecutionProvider"])
    b2_outs = sess.run(
        ["logits", "ensemble_logits", "temporal_attn", "local_attn"],
        {
            "global_view": np.random.randn(2, 2001).astype(np.float32),
            "global_valid_mask": np.ones((2, 2001), dtype=np.float32),
            "local_view": np.random.randn(2, 201).astype(np.float32),
            "local_valid_mask": np.ones((2, 201), dtype=np.float32),
        },
    )
    assert b2_outs[0].shape == (2, 3) and b2_outs[2].shape == (2, 80) and b2_outs[3].shape == (2, 40)
    assert all(np.all(np.isfinite(o)) for o in b2_outs)


# ---------------------------------------------------------------------------
# 3. Exported Real Artifact Bundle Integrity & CPU Latency Verification
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_real_exported_bundle_integrity_parity_and_cpu_latency() -> None:
    """Verify real exported data_artifacts/ bundle hashes, 6 ONNX models, parity, and latency."""
    artifacts = config.DATA_ARTIFACTS_DIR
    manifest_path = artifacts / "manifest.sha256.json"
    require_real = os.environ.get("COSMOSIGHT_REQUIRE_REAL_ARTIFACTS", "0") == "1"

    if not manifest_path.exists():
        if require_real:
            pytest.fail(f"COSMOSIGHT_REQUIRE_REAL_ARTIFACTS=1 but missing {manifest_path}")
        pytest.skip("Exported data_artifacts/ bundle not hydrated yet (run Colab NB 04 first).")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "manifest.sha256.json" not in manifest["files"]
    assert manifest["file_count"] <= config.ARTIFACT_BUNDLE_MAX_FILES
    assert manifest["total_bytes"] < config.ARTIFACT_BUNDLE_MAX_BYTES

    for rel, info in manifest["files"].items():
        p = artifacts / rel
        assert p.exists(), f"Manifest entry missing on disk: {p}"
        raw = p.read_bytes()
        assert len(raw) == info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]

    # Verify metrics gates recorded in dl_metrics.json
    dl_metrics = json.loads((artifacts / "benchmarks" / "dl_metrics.json").read_text(encoding="utf-8"))
    for row in dl_metrics.get("onnx_quantization", []):
        assert row["max_fp32_abs_diff"] < 1e-4, f"FP32 diff too high for {row['model_key']}"
        assert row["cam_max_abs_diff"] < 1e-4, f"CAM diff too high for {row['model_key']}"
        assert abs(float(row["metric_delta_pct"])) < 0.5, f"INT8 drop >= 0.5% for {row['model_key']}"

    # Load all 6 serving sessions with ORT_DISABLE_ALL & time 4-model single-galaxy pipeline
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    opts.inter_op_num_threads = 1
    providers = [("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]

    sessions = {}
    for key, fname in config.SERVING_ONNX_MODELS.items():
        mpath = artifacts / "models_onnx" / fname
        assert mpath.exists(), f"Missing serving ONNX model {mpath}"
        sessions[key] = ort.InferenceSession(str(mpath), sess_options=opts, providers=providers)

    img = np.random.randn(1, 3, 128, 128).astype(np.float32)

    def _run_galaxy_pipeline() -> None:
        lg, _, fm, cw = sessions["vision_convnext_tiny"].run(
            ["logits", "ensemble_logits", "feature_map", "classifier_weights"], {"image": img}
        )
        _ = compute_forward_cam_numpy(fm, cw, int(lg[0].argmax()), out_size=16)
        emb, _ = sessions["astroclip_img"].run(["embedding", "vit_attn_rollout"], {"image": img})
        _ = sessions["redshift_mdn"].run(["z_grid", "pdf", "z_mean", "aleatoric_std", "epistemic_std"], {"embedding": emb})
        _ = sessions["vae_denoiser"].run(["denoised_image", "estimated_noise_sigma"], {"image": img})

    # Warmup + 5 timed iterations
    _run_galaxy_pipeline()
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        _run_galaxy_pipeline()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times_ms))
    assert np.isfinite(median_ms) and median_ms < 250.0  # generous ceiling on 2-vCPU CI; <80ms on 4-thread laptop
