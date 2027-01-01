"""Phase 1 anti-leakage split, astronomical physics transform, BLS parity, and GNN unit tests.

All tests run completely offline in < 10 seconds with zero PyTorch dependency.
Minimal in-memory mathematical arrays are used exclusively to validate physical
formulas, spherical geometry, and leakage detectors (never to train or score models).
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy_healpix import HEALPix

from dl import config
from dl.data.splits import (
    assign_gz10_sky_splits,
    assign_mmu_sky_split,
    assign_star_id_splits,
    build_cosmic_web_edges,
    comoving_distance_mpc,
    compute_gnn_scalar_features,
    compute_interior_core_mask,
    compute_min_split_vertex_separation_deg,
)
from dl.data.mmu_loader import _extract_grz_cube, _extract_rgb_cutout, _extract_spectrum_arrays
from dl.data.tess_loader import _resolve_star_labels_and_subsample
from dl.data.transforms import (
    apply_d4_transform,
    apply_spectrum_norm,
    astropy_blind_bls,
    build_dual_view_lightcurve,
    center_crop_rgb,
    compute_spectroscopic_quenching_indices,
    downsample_spectrum_preview,
    fit_spectrum_norm_stats,
    inject_rgb_noise,
    invert_d4_transform,
    lupton_asinh_rgb,
    make_log_wavelength_grid,
    numpy_blind_bls,
    resample_spectrum,
    sanitize_and_crop_cutout,
)
from dl.eval.leak_audit import (
    audit_cosmic_web_graphs,
    audit_cross_catalog_sky_overlap,
    audit_sky_splits,
    audit_star_id_splits,
    generate_data_audit_report,
)


def _sample_points_in_tiles(tile_ids: tuple[int, ...], per_tile: int = 3) -> tuple[np.ndarray, np.ndarray]:
    hp = HEALPix(nside=config.HEALPIX_NSIDE, order="nested")
    lon, lat = hp.healpix_to_lonlat(list(tile_ids))
    ra = np.repeat(lon.to_value(u.deg), per_tile)
    dec = np.repeat(lat.to_value(u.deg), per_tile)
    rng = np.random.default_rng(config.SEED)
    # Small jitter staying strictly inside the Order-4 tile (~3.6 deg wide)
    ra = (ra + rng.uniform(-0.3, 0.3, size=ra.size)) % 360.0
    dec = np.clip(dec + rng.uniform(-0.3, 0.3, size=dec.size), -89.0, 89.0)
    return ra, dec


@pytest.mark.unit
def test_healpix_polygon_vertex_separation_meets_guard_requirement() -> None:
    """Exact spherical polygon-vertex gaps must exceed MIN_SPLIT_SEPARATION_DEG (> GNN 2 deg)."""
    sep_tv = compute_min_split_vertex_separation_deg(
        config.TRAIN_HEALPIX_TILES, config.VAL_HEALPIX_TILES
    )
    sep_vt = compute_min_split_vertex_separation_deg(
        config.VAL_HEALPIX_TILES, config.TEST_HEALPIX_TILES
    )
    sep_tt = compute_min_split_vertex_separation_deg(
        config.TRAIN_HEALPIX_TILES, config.TEST_HEALPIX_TILES
    )
    assert sep_tv >= config.MIN_SPLIT_SEPARATION_DEG
    assert sep_vt >= config.MIN_SPLIT_SEPARATION_DEG
    assert sep_tt >= 14.0
    assert min(sep_tv, sep_vt) > config.GNN_MAX_ANG_PREFILTER_DEG


@pytest.mark.unit
def test_sky_split_assignment_and_leakage_detector() -> None:
    """Verify clean tile assignment passes audit and injected sky overlap is caught."""
    ra_tr, dec_tr = _sample_points_in_tiles(config.TRAIN_HEALPIX_TILES, per_tile=2)
    ra_va, dec_va = _sample_points_in_tiles(config.VAL_HEALPIX_TILES, per_tile=2)
    ra_te, dec_te = _sample_points_in_tiles(config.TEST_HEALPIX_TILES, per_tile=2)

    ra = np.concatenate([ra_tr, ra_va, ra_te])
    dec = np.concatenate([dec_tr, dec_va, dec_te])
    splits, _ = assign_mmu_sky_split(ra, dec)

    clean_audit = audit_sky_splits(ra, dec, splits)
    assert clean_audit["passed"] is True
    assert clean_audit["sky_leakage_overlap_count"] == 0

    # Inject a deliberate sky leak: relabel one Test point as Train
    leaked = splits.copy()
    leaked[-1] = "train"
    bad_audit = audit_sky_splits(ra, dec, leaked)
    assert bad_audit["passed"] is False
    assert bad_audit["sky_leakage_overlap_count"] > 0


@pytest.mark.unit
def test_gz10_cross_catalog_protection_and_guard_drop() -> None:
    """GZ10 galaxies inside MMU Train/Val/Test must lock to matching split; Guard tiles dropped."""
    ra_tr, dec_tr = _sample_points_in_tiles(config.TRAIN_HEALPIX_TILES, per_tile=2)
    ra_g, dec_g = _sample_points_in_tiles(config.ALL_GUARD_HEALPIX_TILES, per_tile=2)
    ra_va, dec_va = _sample_points_in_tiles(config.VAL_HEALPIX_TILES, per_tile=2)
    ra_te, dec_te = _sample_points_in_tiles(config.TEST_HEALPIX_TILES, per_tile=2)

    # Add 200 all-sky galaxies strictly outside the NGC MMU strip
    rng = np.random.default_rng(123)
    ra_out = rng.uniform(10.0, 120.0, size=200)
    dec_out = rng.uniform(-30.0, 30.0, size=200)

    ra = np.concatenate([ra_tr, ra_g, ra_va, ra_te, ra_out])
    dec = np.concatenate([dec_tr, dec_g, dec_va, dec_te, dec_out])
    labels = rng.integers(0, 10, size=ra.size)

    splits, hp4, _ = assign_gz10_sky_splits(ra, dec, labels, seed=config.SEED)
    audit = audit_cross_catalog_sky_overlap(ra, dec, splits)
    assert audit["passed"] is True
    assert audit["cross_catalog_leak_count"] == 0
    assert audit["row_counts"]["dropped"] == ra_g.size

    # Verify MMU Train tiles never appear in GZ10 Val or Test
    val_test_hp4 = set(int(p) for p in hp4[(splits == "val") | (splits == "test")])
    assert val_test_hp4.isdisjoint(config.TRAIN_HEALPIX_TILES)
    assert val_test_hp4.isdisjoint(config.ALL_GUARD_HEALPIX_TILES)


@pytest.mark.unit
def test_star_id_splits_and_multisector_label_conflict_priority() -> None:
    """Strict tic_id isolation (0 shared stars) and planet > EB > non-transit priority."""
    df_multi = pd.DataFrame(
        {
            "tic_id": [101, 101, 202, 202, 303, 404, 505, 606, 707, 808],
            "label": ["non_transit", "planet", "false_positive", "eclipsing_binary",
                      "non_transit", "planet", "eclipsing_binary", "non_transit", "planet", "eclipsing_binary"],
        }
    )
    resolved = _resolve_star_labels_and_subsample(df_multi, target_eb=100, target_non_transit=100)
    # TIC 101 had non_transit + planet -> both rows must become 0 (planet)
    assert set(resolved.loc[resolved["tic_id"] == 101, "label_id"]) == {0}
    # TIC 202 had false_positive + EB -> both rows must become 1 (EB)
    assert set(resolved.loc[resolved["tic_id"] == 202, "label_id"]) == {1}

    rng = np.random.default_rng(config.SEED)
    star_ids = np.repeat(np.arange(1000, 1120), 3)
    labels = np.repeat(rng.integers(0, 3, size=120), 3)
    splits = assign_star_id_splits(star_ids, labels, seed=config.SEED)
    res = audit_star_id_splits(star_ids, splits)
    assert res["passed"] is True
    assert res["star_leakage_overlap_count"] == 0


@pytest.mark.unit
def test_lupton_asinh_rgb_sanitization_sky_noise_and_crop() -> None:
    """Calibrated Lupton RGB must keep 1-sigma DR10 sky noise < 0.03 and handle NaNs."""
    rng = np.random.default_rng(7)
    flux = rng.normal(0.0, 0.005, size=(3, 160, 160)).astype(np.float32)
    # Add a central bright galaxy core
    yy, xx = np.ogrid[:160, :160]
    r2 = (yy - 80) ** 2 + (xx - 80) ** 2
    flux[0] += 1.5 * np.exp(-r2 / 36.0)
    flux[1] += 3.0 * np.exp(-r2 / 36.0)
    flux[2] += 5.0 * np.exp(-r2 / 36.0)
    # Inject NaNs and masked hot pixels
    flux[0, 5, 5] = np.nan
    mask = np.zeros_like(flux, dtype=np.int32)
    mask[1, 10, 10] = 1
    ivar = np.full_like(flux, 1.0 / (0.005**2))

    clean, sky_sig = sanitize_and_crop_cutout(flux, ivar_grz=ivar, mask_grz=mask)
    assert clean.shape == (3, 128, 128)
    assert np.all(np.isfinite(clean))
    assert np.allclose(sky_sig, 0.005, atol=1e-3)

    rgb = lupton_asinh_rgb(clean)
    assert rgb.shape == (3, 128, 128)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0
    # Verify outer sky border stays dark (< 0.03) rather than blue background snow
    border_mean_b = float(rgb[2, :8, :].mean())
    assert border_mean_b < 0.03

    # Verify noise injection bounds and GZ10 exact 128x128 crop
    noisy, sigma_read = inject_rgb_noise(rgb, rng=rng)
    assert noisy.shape == rgb.shape and noisy.min() >= 0.0 and noisy.max() <= 1.0
    assert 0.02 <= sigma_read <= 0.09
    assert center_crop_rgb(np.zeros((256, 256, 3), dtype=np.uint8)).shape == (128, 128, 3)

    # Verify prefixed 4-band DR10 South names ('des-g','des-r','des-i','des-z') + LSDB _ls suffix
    cube4 = np.stack([np.full((4, 4), float(v), dtype=np.float32) for v in (1, 2, 99, 3)], axis=0)
    flx3, _, _ = _extract_grz_cube(
        {"image_ls": {"band": ["des-g", "des-r", "des-i", "des-z"], "flux": cube4.tolist()}}
    )
    assert flx3.shape == (3, 4, 4)
    assert [float(flx3[c, 0, 0]) for c in range(3)] == [1.0, 2.0, 3.0]

    # Verify nested-pandas DataFrame spectrum & DR10 rgb PNG fast-path extraction
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((160, 160, 3), 42, dtype=np.uint8)).save(buf, format="PNG")
    rgb_128, s_sig = _extract_rgb_cutout({"rgb_ls": {"bytes": buf.getvalue(), "path": None}})
    assert rgb_128.shape == (128, 128, 3) and s_sig.shape == (3,)
    spec_df = pd.DataFrame(
        {
            "lambda": np.linspace(3600.0, 9600.0, 100),
            "flux": np.ones(100),
            "ivar": np.ones(100),
            "mask": np.zeros(100, dtype=bool),
        }
    )
    lam_o, flx_o, ivr_o, msk_o = _extract_spectrum_arrays({"spectrum_spec": spec_df})
    assert lam_o.shape == (100,) and flx_o.shape == (100,) and ivr_o.shape == (100,) and msk_o.shape == (100,)


@pytest.mark.unit
def test_d4_dihedral_exact_invertibility_and_flux_conservation() -> None:
    """All 8 D4 group elements must invert bit-exactly and conserve total integrated flux."""
    rng = np.random.default_rng(11)
    img = rng.uniform(0.0, 1.0, size=(3, 16, 16)).astype(np.float32)
    total_flux = float(img.sum())
    seen_hashes: set[bytes] = set()
    for k in range(8):
        t = apply_d4_transform(img, k, channels_first=True)
        seen_hashes.add(t.tobytes())
        assert float(t.sum()) == pytest.approx(total_flux, rel=1e-6)
        inv = invert_d4_transform(t, k, channels_first=True)
        np.testing.assert_array_equal(inv, img)
    assert len(seen_hashes) == 8


@pytest.mark.unit
def test_log_wavelength_grid_resampling_and_train_only_norm() -> None:
    """Verify constant velocity bin spacing (~259.45 km/s), ivar weighting, and preview."""
    centers, edges = make_log_wavelength_grid()
    assert centers.shape == (1024,)
    assert centers[0] == pytest.approx(3800.0, rel=1e-5)
    assert centers[-1] == pytest.approx(9200.0, rel=1e-5)
    expected_dv = config.SPEED_OF_LIGHT_KMS * np.log(9200.0 / 3800.0) / 1023.0
    dv_edges = config.SPEED_OF_LIGHT_KMS * np.diff(np.log(edges))
    assert np.allclose(dv_edges, expected_dv, rtol=1e-12)
    dv_centers = config.SPEED_OF_LIGHT_KMS * np.diff(np.log(centers.astype(np.float64)))
    assert np.allclose(dv_centers, expected_dv, rtol=5e-4)
    assert dv_edges[0] == pytest.approx(259.12, abs=0.1)

    lam_obs = np.linspace(3600.0, 9600.0, 4000)
    flx = np.full_like(lam_obs, 4.0)
    ivr = np.ones_like(lam_obs)
    scaled, mask, frac, ok = resample_spectrum(lam_obs, flx, ivr)
    assert ok is True and frac == pytest.approx(1.0)
    assert scaled.shape == (1024,) and mask.all()

    # Low valid fraction (< 80%) must be rejected
    ivr_bad = np.zeros_like(lam_obs)
    ivr_bad[:1000] = 1.0
    _, _, frac_bad, ok_bad = resample_spectrum(lam_obs, flx, ivr_bad)
    assert ok_bad is False and frac_bad < 0.80

    mu, sig = fit_spectrum_norm_stats(scaled[None, :], mask[None, :])
    norm, m_f32 = apply_spectrum_norm(scaled, mask, mu, sig)
    assert norm.shape == (1024,) and np.all(np.isfinite(norm))
    assert downsample_spectrum_preview(norm, m_f32).shape == (64,)


@pytest.mark.unit
def test_spectroscopic_quenching_indices_analytical() -> None:
    """Validate D_n(4000) and EW(Halpha) on analytical quenched vs. star-forming templates."""
    z = 0.15
    lam_rest = np.linspace(3500.0, 7500.0, 5000)
    lam_obs = lam_rest * (1.0 + z)
    ivar = np.ones_like(lam_obs)

    # Quenched red galaxy: F_nu jumps 2.0x across 4000 A (F_lambda proportional to F_nu / lambda^2), zero Halpha
    fnu_q = np.where(lam_rest >= 3975.0, 2.0, 1.0)
    flam_q = fnu_q / (lam_rest**2) * 1e7
    q_res = compute_spectroscopic_quenching_indices(lam_obs, flam_q, ivar, z_spec=z)
    assert q_res["quench_valid"] is True
    assert q_res["dn4000"] == pytest.approx(2.0, rel=1e-2)
    assert abs(q_res["ew_halpha_a"]) < 0.5
    assert q_res["is_quenched_spec"] is True

    # Star-forming blue galaxy: flat F_nu (D_n(4000) ~ 1.0) + strong Gaussian Halpha emission line (EW ~ 25 A)
    flam_sf = (1.0 / (lam_rest**2)) * 1e7
    c_ha = float(np.median(flam_sf[(lam_rest >= 6480.0) & (lam_rest <= 6530.0)]))
    sigma_line = 3.0
    amp = 25.0 * c_ha / (sigma_line * np.sqrt(2.0 * np.pi))
    flam_sf = flam_sf + amp * np.exp(-0.5 * ((lam_rest - 6564.61) / sigma_line) ** 2)
    sf_res = compute_spectroscopic_quenching_indices(lam_obs, flam_sf, ivar, z_spec=z)
    assert sf_res["quench_valid"] is True
    assert sf_res["dn4000"] == pytest.approx(1.0, rel=1e-2)
    assert sf_res["ew_halpha_a"] == pytest.approx(25.0, abs=2.0)
    assert sf_res["is_quenched_spec"] is False


@pytest.mark.unit
def test_dual_view_lightcurve_padding_strip_and_bls_parity() -> None:
    """Verify n_real repeat-padding strip, view shapes, and NumPy vs Astropy BLS period parity."""
    rng = np.random.default_rng(config.SEED)
    n_real = 4000
    t_start, t_end = 1500.0, 1527.0  # 27-day TESS sector
    t = np.linspace(t_start, t_end, n_real)
    true_period = 3.42
    true_t0 = 1501.3
    true_dur = 0.14

    flux_clean = 1.0 + rng.normal(0.0, 0.0005, size=n_real)
    phase = ((t - true_t0 + 0.5 * true_period) % true_period) - 0.5 * true_period
    flux_clean[np.abs(phase) <= 0.5 * true_dur] -= 0.008  # clear 8,000 ppm transit

    # Append 2,000 bogus repeat-padded tail points that MUST be stripped at n_real
    padded = np.concatenate([flux_clean, np.full(2000, 999.0)])

    np_bls = numpy_blind_bls(t, flux_clean - 1.0)
    ap_bls = astropy_blind_bls(t, flux_clean - 1.0)

    # Allow exact fundamental or half/double harmonic parity check (strict fundamental here)
    assert abs(np_bls["period_days"] - true_period) / true_period < 0.02
    assert abs(ap_bls["period_days"] - true_period) / true_period < 0.02
    assert abs(np_bls["period_days"] - ap_bls["period_days"]) / ap_bls["period_days"] < 0.02

    views = build_dual_view_lightcurve(
        flux_raw=padded, t_start=t_start, t_end=t_end, n_real=n_real, use_astropy_bls=False
    )
    assert views["global_view"].shape == (2001,)
    assert views["global_valid_mask"].shape == (2001,)
    assert views["local_view"].shape == (201,)
    assert views["local_valid_mask"].shape == (201,)
    assert views["n_finite"] == n_real
    assert views["global_view"].min() >= -20.0 and views["global_view"].max() <= 10.0
    # Transit dip should sit near center of local_view (index ~100)
    assert float(views["local_view"][90:111].min()) < -3.0


@pytest.mark.unit
def test_cosmology_scalar_features_and_cosmic_web_graph() -> None:
    """Validate Planck 2018 D_M(z), Pillar 7 node features, 3D comoving edges, and interior mask."""
    # Planck 2018 (H0=67.4, Om=0.315): D_M(z=0.1) ≈ 433.6 Mpc, D_M(z=0.3) ≈ 1235.5 Mpc
    dm = comoving_distance_mpc(np.array([0.1, 0.3]))
    assert dm[0] == pytest.approx(433.6, abs=5.0)
    assert dm[1] == pytest.approx(1235.5, abs=10.0)

    feats, meds = compute_gnn_scalar_features(
        flux_r=np.array([10.0, 20.0, 15.0]),
        ebv=np.array([0.02, 0.03, np.nan]),
        shape_r_arcsec=np.array([1.5, np.nan, 2.0]),
        shape_e1=np.array([0.1, np.nan, -0.2]),
        shape_e2=np.array([0.0, 0.1, 0.2]),
        z=np.array([0.10, 0.1005, 0.25]),
    )
    assert np.all(np.isfinite(feats["abs_mag_r"]))
    assert np.all(np.isfinite(feats["log_shape_r_kpc"]))
    assert np.all(np.isfinite(feats["ellipticity"]))
    assert meds["shape_r"] == pytest.approx(1.75)

    # 2 nearby galaxies at z~0.10 (r_p < 1 Mpc, dv < 200 km/s) + 1 distant galaxy at z=0.25
    ra = np.array([212.0, 212.05, 212.02])
    dec = np.array([0.0, 0.02, 0.01])
    z = np.array([0.1000, 0.1005, 0.2500])
    g = build_cosmic_web_edges(ra, dec, z, feats["abs_mag_r"])
    assert g["edge_index"].shape == (2, 2)  # undirected pair (0,1) and (1,0); node 2 isolated
    assert g["edge_attr"].shape == (2, 4)
    assert np.all(np.isfinite(g["edge_attr"]))

    gnn_audit = audit_cosmic_web_graphs({"train": g, "val": g, "test": g}, {"train": 3, "val": 3, "test": 3})
    assert gnn_audit["passed"] is True

    # Interior mask for center of showcase Test tile 1625 at low z vs z=0.30
    hp = HEALPix(nside=config.HEALPIX_NSIDE, order="nested")
    lon_c, lat_c = hp.healpix_to_lonlat([config.SHOWCASE_TEST_TILE])
    ra_c = np.repeat(lon_c.to_value(u.deg), 2)
    dec_c = np.repeat(lat_c.to_value(u.deg), 2)
    core = compute_interior_core_mask(ra_c, dec_c, np.array([0.15, 0.30]), config.TEST_HEALPIX_TILES)
    assert bool(core[0]) is True and bool(core[1]) is False


@pytest.mark.unit
def test_generate_data_audit_report_end_to_end(tmp_path: Path) -> None:
    """Verify leak_audit.py writes a passing JSON report across all 3 curated catalogs."""
    curated = tmp_path / "curated"
    (curated / "mmu" / "cosmic_web_graphs").mkdir(parents=True)
    (curated / "gz10").mkdir(parents=True)
    (curated / "tess").mkdir(parents=True)

    ra_tr, dec_tr = _sample_points_in_tiles(config.TRAIN_HEALPIX_TILES, per_tile=2)
    ra_va, dec_va = _sample_points_in_tiles(config.VAL_HEALPIX_TILES, per_tile=2)
    ra_te, dec_te = _sample_points_in_tiles(config.TEST_HEALPIX_TILES, per_tile=2)
    ra = np.concatenate([ra_tr, ra_va, ra_te])
    dec = np.concatenate([dec_tr, dec_va, dec_te])
    sp, _ = assign_mmu_sky_split(ra, dec)
    pd.DataFrame(
        {
            "ra": ra,
            "dec": dec,
            "split": sp,
            "z": np.full(ra.size, 0.12),
            "quench_valid": np.ones(ra.size, dtype=bool),
            "is_quenched_spec": np.zeros(ra.size, dtype=bool),
            "log_mstar": np.full(ra.size, 10.5),
        }
    ).to_parquet(curated / "mmu" / "mmu_catalog.parquet", index=False)

    for s in ("train", "val", "test"):
        np.savez(
            curated / "mmu" / "cosmic_web_graphs" / f"{s}_edges.npz",
            edge_index=np.zeros((2, 0), dtype=np.int64),
            edge_attr=np.zeros((0, 4), dtype=np.float32),
        )

    gz_splits, _, _ = assign_gz10_sky_splits(ra, dec, np.zeros(ra.size, dtype=np.int64))
    pd.DataFrame({"ra": ra, "dec": dec, "split": gz_splits, "label": np.zeros(ra.size, dtype=np.int32)}).to_parquet(
        curated / "gz10" / "gz10_catalog.parquet", index=False
    )

    star_ids = np.array([f"TIC_{i}" for i in range(30)])
    lc_labels = np.array([i % 3 for i in range(30)])
    lc_splits = assign_star_id_splits(star_ids, lc_labels)
    pd.DataFrame({"star_id": star_ids, "split": lc_splits, "label": lc_labels}).to_parquet(
        curated / "tess" / "tess_catalog.parquet", index=False
    )

    out_json = tmp_path / "phase1_data_audit.json"
    report = generate_data_audit_report(work_dir=tmp_path, output_path=out_json, strict=True)
    assert report["all_checks_passed"] is True
    assert out_json.exists()
