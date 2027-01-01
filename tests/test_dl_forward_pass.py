"""Phase 2 & 3 tests: offline astro_metrics, descriptors & anomaly calibration + Colab PyTorch checks.

Offline unit tests run cleanly on the local 8 GB laptop with zero PyTorch installed.
PyTorch architecture forward/backward shape, gradient, and finite-masking tests are
guarded cleanly via ``pytest.importorskip("torch")`` and ``@pytest.mark.requires_torch``
for execution on Colab Pro / headless ``colab-mcp``.
"""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pytest

from dl import config
from dl.baselines.classic_ml_baselines import (
    extract_galaxy_handcrafted_features,
    extract_lightcurve_features,
)
from dl.eval.astro_metrics import (
    compute_anomaly_enrichment,
    compute_classification_metrics,
    compute_ece,
    compute_hdi_intervals,
    compute_image_restoration_metrics,
    compute_posterior_calibration,
    compute_redshift_metrics,
    compute_retrieval_metrics,
    compute_transit_metrics,
    detect_posterior_modes,
)
from dl.pillars.p05_generative_anomaly import CosmicAnomalyScorer


# ---------------------------------------------------------------------------
# 1. Local Offline Unit Tests (Zero PyTorch Dependency)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_phase2_torch_modules_syntax_clean() -> None:
    """Ensure all Phase 2 & Phase 3 modules compile cleanly and Colab notebooks stay headless-safe."""
    pillar_files = [
        config.PROJECT_ROOT / "dl" / "pillars" / "p01_vision_backbones.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p02_exoplanet_seq.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p03_ssl_pretrain.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p04_astroclip.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p05_generative_anomaly.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p06_mdn_uncertainty.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p07_cosmic_gnn.py",
        config.PROJECT_ROOT / "dl" / "pillars" / "p08_xai_onnx.py",
    ]
    for path in pillar_files:
        assert path.exists(), f"Missing {path}"
        py_compile.compile(str(path), doraise=True)

    for nb_name in (
        "02_train_vision_ssl_sequence.ipynb",
        "03_train_astroclip_gen_flow_gnn.ipynb",
        "04_export_onnx_showcase_bundle.ipynb",
    ):
        nb_path = config.PROJECT_ROOT / "notebooks_colab" / nb_name
        assert nb_path.exists(), f"Missing notebook {nb_path}"
        nb_json = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb_json["nbformat"] == 4
        assert len(nb_json["cells"]) >= 4
        first_code = next(c for c in nb_json["cells"] if c["cell_type"] == "code")
        src = "".join(first_code["source"])
        assert "USE_GOOGLE_DRIVE = False" in src


@pytest.mark.unit
def test_p05_cosmic_anomaly_scorer_validation_calibration_and_config_size() -> None:
    """Verify validation-fitted 64-D PCA + Ledoit-Wolf anomaly scorer & compact JSON export."""
    rng = np.random.default_rng(config.SEED)
    n_val, d = 160, 256
    base = rng.normal(0.0, 0.25, size=(n_val, d)).astype(np.float32)
    base[:, 0] += 3.0
    val_img = base / np.linalg.norm(base, axis=1, keepdims=True)
    val_spec = val_img + rng.normal(0.0, 0.05, size=(n_val, d)).astype(np.float32)
    val_spec /= np.linalg.norm(val_spec, axis=1, keepdims=True)
    val_mse = rng.uniform(0.005, 0.015, size=n_val).astype(np.float32)

    scorer = CosmicAnomalyScorer(pca_dim=64).fit_on_validation(
        val_emb_img=val_img,
        val_emb_spec=val_spec,
        val_vae_recon_mse=val_mse,
        ref_emb_img=val_img,
    )

    # Construct 1 inlier + 1 extreme multi-modal outlier
    inlier_img = val_img[:1]
    inlier_spec = val_spec[:1]
    outlier_img = np.zeros((1, d), dtype=np.float32)
    outlier_img[0, 1] = 1.0  # orthogonal to inlier cluster
    outlier_spec = -outlier_img  # opposite spectrum

    q_img = np.vstack([inlier_img, outlier_img])
    q_spec = np.vstack([inlier_spec, outlier_spec])
    q_mse = np.array([0.01, 0.25], dtype=np.float32)

    cat = scorer.score_catalog(q_img, q_spec, q_mse)
    assert cat["anomaly_score"][1] > cat["anomaly_score"][0] + 5.0

    live = scorer.score_live_image_only(q_img, ref_emb_img=val_img)
    expected_live = 0.50 * live["s_mah_clip"] + 0.50 * live["s_knn_clip"]
    np.testing.assert_allclose(live["anomaly_img_score"], expected_live, atol=1e-5)
    assert live["anomaly_img_score"][1] > live["anomaly_img_score"][0] + 3.0

    assert CosmicAnomalyScorer.assign_reason_tag(3.0, 3.1, 0.2) == "Multi-Modal Anomaly"
    assert CosmicAnomalyScorer.assign_reason_tag(2.0, 0.5, 0.1) == "High Reconstruction Residual"
    assert CosmicAnomalyScorer.assign_reason_tag(0.2, 2.1, 0.3) == "Latent Space Outlier"
    assert CosmicAnomalyScorer.assign_reason_tag(0.1, 0.2, 2.4) == "Image-Spectrum Mismatch"

    cfg_dict = scorer.to_preprocess_config_dict()
    encoded = json.dumps(cfg_dict)
    assert len(encoded) < 250_000, f"Calibration payload too large: {len(encoded)} bytes"
    assert cfg_dict["pca_dim"] == 64
    assert len(cfg_dict["clip_mu_256"]) == 256
    assert len(cfg_dict["pca_components_kx256"]) == 64
    assert len(cfg_dict["prec_kxk"]) == 64


@pytest.mark.unit
def test_classic_ml_feature_extractors_exact_dimensions_and_finiteness() -> None:
    """Verify exact (B, 350) vision descriptors and (B, 42) transit descriptors."""
    rng = np.random.default_rng(config.SEED)
    imgs_u8 = rng.integers(0, 255, size=(4, 128, 128, 3), dtype=np.uint8)
    f_vis = extract_galaxy_handcrafted_features(imgs_u8)
    assert f_vis.shape == (4, 350)
    assert f_vis.dtype == np.float32
    assert np.all(np.isfinite(f_vis))

    # Also test CHW float [0, 1] input parity
    f_vis_chw = extract_galaxy_handcrafted_features(np.transpose(imgs_u8.astype(np.float32) / 255.0, (0, 3, 1, 2)))
    np.testing.assert_allclose(f_vis, f_vis_chw, atol=1e-5)

    gv = rng.normal(0.0, 1.0, size=(4, 2001)).astype(np.float32)
    gm = np.ones((4, 2001), dtype=np.uint8)
    gm[:, 200:300] = 0
    lv = rng.normal(0.0, 1.0, size=(4, 201)).astype(np.float32)
    lv[:, 95:106] -= 5.0
    lm = np.ones((4, 201), dtype=np.uint8)
    f_lc = extract_lightcurve_features(gv, gm, lv, lm)
    assert f_lc.shape == (4, 42)
    assert f_lc.dtype == np.float32
    assert np.all(np.isfinite(f_lc))


@pytest.mark.unit
def test_classification_ece_and_transit_metrics_analytical() -> None:
    """Verify Macro-F1, Rare-Merger PR-AUC, ECE, and exact conservative Recall@1%FPR."""
    # Perfect 10-class predictions -> Macro-F1 = 1.0, Merger PR-AUC = 1.0, ECE ≈ 0.0
    y = np.arange(10).repeat(5)
    probs = np.full((y.size, 10), 1e-4, dtype=np.float64)
    probs[np.arange(y.size), y] = 1.0 - 9e-4
    m = compute_classification_metrics(y, probs)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["top1_acc"] == pytest.approx(1.0)
    assert m["merger_pr_auc"] == pytest.approx(1.0)
    assert m["ece"] < 0.002

    # Conservative Recall@1%FPR: 100 negatives, 20 positives; 15 positives above highest negative
    y_lc = np.array([0] * 20 + [1] * 50 + [2] * 50)
    p_lc = np.zeros((120, 3), dtype=np.float64)
    p_lc[:15, 0] = 0.95  # 15 planets above all negatives
    p_lc[15:20, 0] = 0.40  # 5 planets below some negatives
    p_lc[20:25, 0] = 0.60  # 5 hard false positives (5% FPR if included)
    p_lc[25:, 0] = 0.05
    p_lc[:, 1] = (1.0 - p_lc[:, 0]) * 0.5
    p_lc[:, 2] = (1.0 - p_lc[:, 0]) * 0.5
    tm = compute_transit_metrics(y_lc, p_lc, planet_class_id=0)
    assert tm["recall_at_1pct_fpr"] == pytest.approx(15.0 / 20.0, abs=1e-6)
    assert tm["roc_auc"] > 0.90
    assert compute_ece(y_lc, p_lc)["brier"] >= 0.0


@pytest.mark.unit
def test_redshift_retrieval_restoration_anomaly_and_posterior_metrics() -> None:
    """Analytical checks for sigma_NMAD, retrieval R@K, SSIM/flux, AEF, and bimodal HDI/PIT."""
    # Redshift: 9 accurate + 1 catastrophic outlier (|dz|/(1+z) = 0.25 > 0.15)
    zt = np.full(10, 0.20)
    zp = np.array([0.20, 0.201, 0.199, 0.202, 0.198, 0.20, 0.201, 0.199, 0.20, 0.50])
    zm = compute_redshift_metrics(zt, zp)
    assert zm["outlier_rate_pct"] == pytest.approx(10.0)
    assert zm["sigma_nmad"] < 0.005

    # Retrieval: identical unit vectors -> R@1 = 1.0, MedR = 1.0
    rng = np.random.default_rng(config.SEED)
    emb = rng.normal(size=(32, 16))
    rm = compute_retrieval_metrics(emb, emb)
    assert rm["i2s_recall_at_1"] == pytest.approx(1.0)
    assert rm["s2i_recall_at_1"] == pytest.approx(1.0)
    assert rm["i2s_med_rank"] == pytest.approx(1.0)

    # Restoration: identical image -> SSIM = 1.0, flux err = 0%, PSNR = 100 dB
    clean = rng.uniform(0.1, 0.9, size=(2, 3, 32, 32)).astype(np.float32)
    im_same = compute_image_restoration_metrics(clean, clean)
    assert im_same["ssim"] == pytest.approx(1.0, abs=1e-4)
    assert im_same["flux_conservation_err_pct"] == pytest.approx(0.0, abs=1e-5)
    assert im_same["psnr_db"] >= 99.0

    # Anomaly Enrichment Factor: 100 samples, 5 true anomalies ranked in top 5 -> AEF@5% = 20.0
    scores = np.linspace(10.0, 0.0, 100)
    truth = np.zeros(100, dtype=bool)
    truth[:5] = True
    am = compute_anomaly_enrichment(scores, truth)
    assert am["aef_1pct"] == pytest.approx(20.0)
    assert am["aef_5pct"] == pytest.approx(20.0)
    assert am["auroc"] == pytest.approx(1.0)

    # Bimodal posterior detection & PIT calibration on exact Gaussian draws
    zg = np.linspace(0.0009375, 0.4490625, 240)
    pdf_bi = 0.5 * np.exp(-0.5 * ((zg - 0.10) / 0.015) ** 2) + 0.5 * np.exp(-0.5 * ((zg - 0.30) / 0.015) ** 2)
    modes = detect_posterior_modes(zg, pdf_bi)
    assert len(modes) == 2
    intervals = compute_hdi_intervals(zg, pdf_bi, cred_mass=0.90)
    assert len(intervals) == 2  # disconnected bimodal 90% HDI

    n_cal = 200
    mu_true = rng.uniform(0.08, 0.35, size=n_cal)
    sig_true = np.full(n_cal, 0.02)
    z_samples = np.clip(rng.normal(mu_true, sig_true), 0.005, 0.445)
    pdfs = np.exp(-0.5 * ((zg[None, :] - mu_true[:, None]) / sig_true[:, None]) ** 2)
    cal = compute_posterior_calibration(
        z_samples,
        zg,
        pdfs,
        components_pi=np.ones((n_cal, 1)),
        components_mu=mu_true[:, None],
        components_sigma=sig_true[:, None],
    )
    assert 80.0 <= cal["coverage_90_pct"] <= 98.0
    assert len(cal["pit_bin_edges"]) == 21
    assert len(cal["pit_bin_densities"]) == 20
    assert cal["pit_ks_stat"] < 0.15


# ---------------------------------------------------------------------------
# 2. PyTorch Forward/Backward & Gradient Flow Tests (Executed on Colab Pro)
# ---------------------------------------------------------------------------
@pytest.mark.requires_torch
def test_p01_convnext_forward_backward_and_cam_equivalence() -> None:
    """Verify ConvNeXtMorphologyNet 4-output ONNX contract and exact Forward-CAM == Grad-CAM."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from dl.pillars.p01_vision_backbones import ConvNeXtMorphologyNet, ViTMorphologyNet

    model = ConvNeXtMorphologyNet(backbone_name="convnext_tiny.fb_in22k_ft_in1k", pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 128, 128, requires_grad=True)
    logits, ens_logits, feat_map, cls_weights = model(x)

    assert logits.shape == (2, 10)
    assert ens_logits.shape == (2, 3, 10)
    assert feat_map.shape == (2, 768, 4, 4)
    assert cls_weights.shape == (10, 768)

    # Prove algebraic equivalence: Forward-Only CAM == autograd Grad-CAM within < 1e-4
    feat_map.retain_grad()
    target_cls = int(logits[0].argmax().item())
    logits[0, target_cls].backward()
    grads = feat_map.grad[0]  # (768, 4, 4)
    alpha = grads.mean(dim=(1, 2))  # (768,)
    grad_cam = torch.relu((alpha[:, None, None] * feat_map[0]).sum(dim=0))
    fwd_cam = torch.relu((cls_weights[target_cls, :, None, None] * feat_map[0]).sum(dim=0))
    # Normalize both to [0, 1] for scale-invariant comparison
    grad_cam_n = grad_cam / grad_cam.max().clamp(min=1e-6)
    fwd_cam_n = fwd_cam / fwd_cam.max().clamp(min=1e-6)
    assert float((grad_cam_n - fwd_cam_n).abs().max().item()) < 1e-4

    # Verify ViT-Small native Attention Rollout shape [B, 8, 8]
    vit = ViTMorphologyNet(pretrained=False)
    v_logits, rollout = vit(torch.randn(2, 3, 128, 128), return_rollout=True)
    assert v_logits.shape == (2, 10)
    assert rollout.shape == (2, 8, 8)
    assert torch.isfinite(rollout).all()


@pytest.mark.requires_torch
def test_p02_exoplanet_seq_forward_backward_and_50pct_cadence_gaps() -> None:
    """Verify DualViewResNet1D & TransitPatchTST shapes, gradients, and 50%-gapped finiteness."""
    torch = pytest.importorskip("torch")
    from dl.pillars.p02_exoplanet_seq import DualViewResNet1D, TransitPatchTST

    gv = torch.randn(2, 2001)
    gm = torch.ones(2, 2001)
    gm[:, :1000] = 0.0  # 50% contiguous cadence gap
    lv = torch.randn(2, 201)
    lm = torch.ones(2, 201)
    lm[:, :100] = 0.0

    rnet = DualViewResNet1D()
    r_logits, r_ens = rnet(gv, gm, lv, lm)
    assert r_logits.shape == (2, 3) and r_ens.shape == (2, 3, 3)
    assert torch.isfinite(r_logits).all()
    r_logits.sum().backward()

    ptst = TransitPatchTST()
    p_logits, p_ens, t_attn, l_attn = ptst(gv, gm, lv, lm)
    assert p_logits.shape == (2, 3) and p_ens.shape == (2, 3, 3)
    assert t_attn.shape == (2, 80) and l_attn.shape == (2, 40)
    assert torch.isfinite(p_logits).all() and torch.isfinite(t_attn).all() and torch.isfinite(l_attn).all()
    p_logits.sum().backward()


@pytest.mark.requires_torch
def test_p03_astro_mae_exact_75pct_masking_and_weight_transfer() -> None:
    """Verify AstroMAE masks exact 48/64 patches and transfers encoder weights cleanly to ViT."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from dl.pillars.p01_vision_backbones import ViTMorphologyNet
    from dl.pillars.p03_ssl_pretrain import AstroMAE

    mae = AstroMAE(mask_ratio=0.75)
    x_norm = torch.randn(2, 3, 128, 128)
    x_01 = torch.rand(2, 3, 128, 128)
    loss, pred_patches, mask = mae(x_norm, x_01)

    assert loss.ndim == 0 and torch.isfinite(loss)
    assert pred_patches.shape == (2, 64, 768)
    assert mask.shape == (2, 64)
    assert torch.all(mask.sum(dim=1) == 48.0)  # Exact 75% masking
    loss.backward()

    vit = ViTMorphologyNet(pretrained=False)
    vit.load_mae_encoder_weights(mae.export_encoder_state_dict())
    out_logits = vit(x_norm)
    assert out_logits.shape == (2, 10)


@pytest.mark.requires_torch
def test_p04_astroclip_forward_backward_shapes_and_infonce() -> None:
    """Verify AstroCLIP dual-encoder shapes, L2 normalization, rollout/spec attn, and InfoNCE grad."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from dl.pillars.p04_astroclip import AstroCLIPModel

    model = AstroCLIPModel(embed_dim=256)
    img = torch.randn(4, 3, 128, 128)
    flx = torch.randn(4, 1024)
    msk = torch.ones(4, 1024)
    msk[:, :128] = 0.0

    loss, z_img, z_spec, vit_rollout, spec_attn = model(img, flx, msk)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert z_img.shape == (4, 256) and z_spec.shape == (4, 256)
    assert vit_rollout.shape == (4, 8, 8) and spec_attn.shape == (4, 128)
    assert torch.allclose(z_img.norm(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(z_spec.norm(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.isfinite(vit_rollout).all() and torch.isfinite(spec_attn).all()
    loss.backward()

    # Check logit_scale clamp <= 100.0
    with torch.no_grad():
        model.logit_scale.fill_(10.0)
    _, scale_val = model.compute_infonce_loss(z_img.detach(), z_spec.detach())
    assert scale_val <= 100.01


@pytest.mark.requires_torch
def test_p05_vae_unet_and_opset18_noise_estimator_forward_backward() -> None:
    """Verify FluxConservingBetaVAE & Slim ConditionalDenoisingUNet shapes, losses, and noise scaling."""
    torch = pytest.importorskip("torch")
    from dl.pillars.p05_generative_anomaly import (
        ConditionalDenoisingUNet,
        FluxConservingBetaVAE,
        flux_conservation_loss,
        torch_ssim_loss,
    )

    clean = torch.rand(2, 3, 128, 128)
    vae = FluxConservingBetaVAE(latent_dim=64)
    rec, mu, logvar = vae(clean)
    assert rec.shape == (2, 3, 128, 128) and mu.shape == (2, 64) and logvar.shape == (2, 64)
    v_loss = vae.compute_loss(rec, clean, mu, logvar)
    assert torch.isfinite(v_loss)
    v_loss.backward()

    unet = ConditionalDenoisingUNet(channel_mean=(0.5, 0.5, 0.5), channel_std=(0.25, 0.25, 0.25))
    low_noise = torch.zeros(1, 3, 128, 128)
    high_noise = torch.randn(1, 3, 128, 128)
    den, sig_lo = unet(low_noise)
    _, sig_hi = unet(high_noise)
    assert den.shape == (1, 3, 128, 128)
    assert sig_lo.shape == (1, 1) and sig_hi.shape == (1, 1)
    assert float(sig_hi.item()) > float(sig_lo.item()) + 0.05
    assert float(den.min().item()) >= 0.0 and float(den.max().item()) <= 1.0

    u_loss = unet.compute_loss(den, clean[:1])
    assert torch.isfinite(u_loss)
    assert float(torch_ssim_loss(clean, clean).item()) == pytest.approx(0.0, abs=1e-4)
    assert float(flux_conservation_loss(clean, clean).item()) == pytest.approx(0.0, abs=1e-6)
    u_loss.backward()


@pytest.mark.requires_torch
def test_p06_mdn_ensemble_truncated_nll_and_8_output_contract() -> None:
    """Verify 3-seed ConditionalMDNEnsemble 8-output ONNX contract, PDF integral, and Val temp."""
    torch = pytest.importorskip("torch")
    from dl.pillars.p06_mdn_uncertainty import ConditionalMDNEnsemble, truncated_mdn_nll

    ens = ConditionalMDNEnsemble(in_dim=256, n_members=3, n_components=10)
    emb = torch.randn(4, 256)
    z_true = torch.tensor([0.05, 0.12, 0.24, 0.33], dtype=torch.float32)

    # Check exact truncated NLL backward on member 0
    pi0, mu0, sig0 = ens.members[0](emb)
    nll = truncated_mdn_nll(pi0, mu0, sig0, z_true)
    assert torch.isfinite(nll)
    nll.backward()

    # Check Val spread temperature calibration
    tau = ens.fit_val_spread_temperature(emb, z_true)
    assert 0.7 <= tau <= 2.0

    ens.eval()
    with torch.no_grad():
        outs = ens(emb)
    assert len(outs) == 8
    z_grid, pdf, z_mean, ale_std, epi_std, c_pi, c_mu, c_sig = outs
    assert z_grid.shape == (240,)
    assert pdf.shape == (4, 240)
    assert z_mean.shape == (4,) and ale_std.shape == (4,) and epi_std.shape == (4,)
    assert c_pi.shape == (4, 30) and c_mu.shape == (4, 30) and c_sig.shape == (4, 30)
    integrals = pdf.sum(dim=-1) * ens.dz
    assert torch.allclose(integrals, torch.ones(4), atol=1e-3)
    assert (ale_std > 0).all() and (epi_std >= 0).all()


@pytest.mark.requires_torch
def test_p07_residual_cosmic_gnn_forward_backward_and_gatv2_attention() -> None:
    """Verify IsolatedNodeMLP, ResidualCosmicGraphSAGE, and ResidualCosmicGATv2 attention export."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from dl.pillars.p07_cosmic_gnn import (
        IsolatedNodeMLP,
        ResidualCosmicGATv2,
        ResidualCosmicGraphSAGE,
    )

    n_nodes = 12
    x = torch.randn(n_nodes, 260)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5]],
        dtype=torch.long,
    )
    edge_attr = torch.randn(edge_index.size(1), 4)

    for mdl in (IsolatedNodeMLP(260), ResidualCosmicGraphSAGE(260), ResidualCosmicGATv2(260)):
        logits = mdl(x, edge_index, edge_attr)
        assert logits.shape == (n_nodes,) and torch.isfinite(logits).all()
        logits.sum().backward()

    gat = ResidualCosmicGATv2(260)
    gat.eval()
    logits, attn_ei, alpha = gat(x, edge_index, edge_attr, return_attention=True)
    assert logits.shape == (n_nodes,)
    assert attn_ei.shape[0] == 2 and attn_ei.shape[1] == alpha.shape[0]
    assert torch.isfinite(alpha).all()
    assert float(alpha.min().item()) >= 0.0 and float(alpha.max().item()) <= 1.0 + 1e-5
