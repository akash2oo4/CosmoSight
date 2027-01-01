"""Multimodal Universe (Legacy Survey DR10 South + DESI DR1 + PROVABGS) tile-by-tile loader.

Streams 20 contiguous Order-4 HEALPix tiles via LSDB/HATS (resumable per-tile checkpoints),
selects explicit ``('g', 'r', 'z')`` bands from 4-band DR10 South cutouts, applies calibrated
DECaLS Lupton Asinh RGB scaling, resamples DESI vacuum optical spectra onto the 1,024-bin
log-wavelength grid, computes non-leaking spectroscopic quenching targets (D_n(4000), EW(Halpha)),
and builds per-split 3D comoving cylindrical Cosmic Web graphs.

Headless CLI (colab-mcp or local):
    python -m dl.data.mmu_loader --work-dir /content/cosmosight_work
    python -m dl.data.mmu_loader --work-dir /tmp/cs_dry --tiles 1625 --max-per-tile 10
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from dl.data.splits import (
    assign_mmu_sky_split,
    build_cosmic_web_edges,
    compute_gnn_scalar_features,
    compute_interior_core_mask,
    radec_to_healpix,
)
from dl.data.transforms import (
    center_crop_rgb,
    compute_spectroscopic_quenching_indices,
    fit_image_norm_stats,
    fit_spectrum_norm_stats,
    lupton_asinh_rgb,
    resample_spectrum,
    sanitize_and_crop_cutout,
)


def _resolve_hf_dataset_sha(hats_or_repo_id: str) -> str:
    """Resolve immutable Hugging Face dataset commit SHA for provenance auditing."""
    repo_id = hats_or_repo_id.replace("hf://datasets/", "").split("@")[0]
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415

        info = HfApi(token=config.get_hf_token()).dataset_info(repo_id)
        return str(info.sha or "unknown")
    except Exception as exc:  # noqa: BLE001
        return f"unresolved:{type(exc).__name__}"


def _get_col(row: dict[str, Any], *names: str, default: Any = None) -> Any:
    """Lookup first present non-None key across LSDB suffixed/unsuffixed column variants."""
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def _to_3d_float_cube(raw: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert Arrow/Pandas nested ``list<list<list<T>>>`` object arrays cleanly to 3D ndarray."""
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.dtype != object:
        return arr.astype(dtype, copy=False)
    bands = []
    for band in raw:
        rows = [np.asarray(r, dtype=dtype) for r in band]
        bands.append(np.stack(rows, axis=0))
    return np.stack(bands, axis=0)


def _extract_grz_cube(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Extract ``(3, H, W)`` ``(g, r, z)`` flux, ivar, and mask from a 4-band DR10 row."""
    img = _get_col(row, "image_ls", "image")
    if isinstance(img, dict):
        bands_raw = img.get("band")
        flux_raw = img.get("flux")
        ivar_raw = img.get("ivar")
        mask_raw = img.get("mask")
    else:
        bands_raw = _get_col(row, "image_ls.band", "image.band", "image_band")
        flux_raw = _get_col(row, "image_ls.flux", "image.flux", "image_flux")
        ivar_raw = _get_col(row, "image_ls.ivar", "image.ivar", "image_ivar")
        mask_raw = _get_col(row, "image_ls.mask", "image.mask", "image_mask")

    if flux_raw is None:
        raise ValueError("Missing image flux array in Legacy Survey row")

    flux_arr = _to_3d_float_cube(flux_raw, dtype=np.float32)
    ivar_arr = _to_3d_float_cube(ivar_raw, dtype=np.float32) if ivar_raw is not None else None
    mask_arr = _to_3d_float_cube(mask_raw, dtype=bool) if mask_raw is not None else None

    if bands_raw is not None:
        decoded = [
            (b.decode("utf-8") if isinstance(b, (bytes, bytearray)) else str(b))
            .strip()
            .lower()
            .split("-")[-1]
            for b in list(bands_raw)
        ]
        idx_map = {b: i for i, b in enumerate(decoded)}
        missing = [b for b in config.IMAGE_BANDS if b not in idx_map]
        if missing:
            raise ValueError(f"Cutout missing required bands {missing}; found {decoded}")
        sel = [idx_map[b] for b in config.IMAGE_BANDS]
        return (
            flux_arr[sel],
            ivar_arr[sel] if ivar_arr is not None else None,
            mask_arr[sel] if mask_arr is not None else None,
        )

    if flux_arr.shape[0] == 4:
        # Legacy Survey DR10 South canonical band order is (g, r, i, z) -> slice [0, 1, 3]
        sel = [0, 1, 3]
        return (
            flux_arr[sel],
            ivar_arr[sel] if ivar_arr is not None else None,
            mask_arr[sel] if mask_arr is not None else None,
        )
    if flux_arr.shape[0] == 3:
        return flux_arr, ivar_arr, mask_arr
    raise ValueError(f"Unsupported band count in Legacy Survey cutout: shape={flux_arr.shape}")


def _extract_spectrum_arrays(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract observed vacuum wavelength, flux, ivar, and mask from a DESI/SDSS row."""
    spec = _get_col(row, "spectrum_spec", "spectrum")
    if isinstance(spec, pd.DataFrame):
        lam = spec["lambda"].to_numpy() if "lambda" in spec.columns else None
        flx = spec["flux"].to_numpy() if "flux" in spec.columns else None
        ivr = spec["ivar"].to_numpy() if "ivar" in spec.columns else None
        msk = spec["mask"].to_numpy() if "mask" in spec.columns else None
    elif isinstance(spec, dict):
        lam = spec.get("lambda")
        flx = spec.get("flux")
        ivr = spec.get("ivar")
        msk = spec.get("mask")
    else:
        lam = _get_col(row, "spectrum_spec.lambda", "spectrum.lambda", "spectrum_lambda")
        flx = _get_col(row, "spectrum_spec.flux", "spectrum.flux", "spectrum_flux")
        ivr = _get_col(row, "spectrum_spec.ivar", "spectrum.ivar", "spectrum_ivar")
        msk = _get_col(row, "spectrum_spec.mask", "spectrum.mask", "spectrum_mask")

    if lam is None or flx is None or ivr is None:
        raise ValueError("Missing spectrum arrays (lambda, flux, ivar)")
    return (
        np.asarray(lam, dtype=np.float64),
        np.asarray(flx, dtype=np.float64),
        np.asarray(ivr, dtype=np.float64),
        np.asarray(msk, dtype=bool) if msk is not None else None,
    )


def _extract_rgb_cutout(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Decode pre-rendered DR10 Lupton Asinh ``rgb`` PNG (160x160x3) -> 128x128x3 uint8 + border sky sigma."""
    rgb_val = _get_col(row, "rgb_ls", "rgb")
    if rgb_val is None:
        raise ValueError("Missing rgb column")
    raw_bytes = rgb_val["bytes"] if isinstance(rgb_val, dict) else rgb_val
    if isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        arr = np.asarray(Image.open(io.BytesIO(bytes(raw_bytes))).convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(raw_bytes, dtype=np.uint8)
    rgb_128 = center_crop_rgb(arr, target_size=config.MODEL_IMAGE_SIZE)
    rgb_01 = rgb_128.astype(np.float32) / 255.0
    border = np.concatenate(
        [
            rgb_01[:8, :, :].reshape(-1, 3),
            rgb_01[-8:, :, :].reshape(-1, 3),
            rgb_01[8:-8, :8, :].reshape(-1, 3),
            rgb_01[8:-8, -8:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(border, axis=0)
    sky_sig = (1.4826 * np.median(np.abs(border - med[None, :]), axis=0)).astype(np.float32)
    return rgb_128, sky_sig


def _make_tile_search_filter(tile_id: int) -> Any:
    """Build an exact LSDB MOCSearch filter covering Order-4 NESTED ``tile_id``."""
    import lsdb  # noqa: PLC0415

    try:
        from mocpy import MOC  # noqa: PLC0415

        moc = MOC.from_healpix_cells(
            ipix=np.array([int(tile_id)], dtype=np.uint64),
            depth=np.array([config.HEALPIX_ORDER], dtype=np.uint8),
            max_depth=config.HEALPIX_ORDER,
        )
        return lsdb.MOCSearch(moc)
    except Exception:  # noqa: BLE001
        import astropy.units as u  # noqa: PLC0415
        from astropy_healpix import HEALPix  # noqa: PLC0415

        hp = HEALPix(nside=config.HEALPIX_NSIDE, order="nested")
        lon, lat = hp.boundaries_lonlat([int(tile_id)], step=8)
        ra_vals = lon.to_value(u.deg).ravel()
        dec_vals = lat.to_value(u.deg).ravel()
        return lsdb.BoxSearch(
            ra=[float(ra_vals.min()) - 0.1, float(ra_vals.max()) + 0.1],
            dec=[float(dec_vals.min()) - 0.1, float(dec_vals.max()) + 0.1],
        )


def _curate_single_tile_lsdb(
    tile_id: int,
    tile_dir: Path,
    max_per_tile: int | None = None,
    use_sdss_fallback: bool = False,
    use_raw_flux: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream, cross-match, filter, and preprocess one Order-4 HEALPix tile via LSDB."""
    done_marker = tile_dir / f"tile_{tile_id}.done"
    cat_path = tile_dir / f"tile_{tile_id}.parquet"
    arr_path = tile_dir / f"tile_{tile_id}.npz"

    if done_marker.exists() and cat_path.exists() and arr_path.exists():
        df_cached = pd.read_parquet(cat_path)
        with np.load(arr_path) as npz:
            return (
                df_cached,
                npz["rgb_uint8"],
                npz["sky_sigma"],
                npz["spec_flux_f16"],
                npz["spec_valid_mask"],
            )

    import lsdb  # noqa: PLC0415 — Colab curation dependency

    sfilter = _make_tile_search_filter(tile_id)
    img_col = "image" if use_raw_flux else "rgb"
    ls_cols = [
        "ra",
        "dec",
        "object_id",
        "EBV",
        "FLUX_G",
        "FLUX_R",
        "FLUX_I",
        "FLUX_Z",
        "SHAPE_R",
        "SHAPE_E1",
        "SHAPE_E2",
        img_col,
    ]
    ls_cat = lsdb.open_catalog(
        config.HF_HATS_LEGACYSURVEY,
        search_filter=sfilter,
        columns=ls_cols,
        filters=[("FLUX_R", ">=", config.MMU_FLUX_R_MIN_NMGY)],
    )

    spec_url = config.HF_HATS_SDSS_DR17_FALLBACK if use_sdss_fallback else config.HF_HATS_DESI_DR1
    if use_sdss_fallback:
        spec_cat = lsdb.open_catalog(spec_url, search_filter=sfilter)
    else:
        spec_cols = [
            "ra",
            "dec",
            "object_id",
            "TARGETID",
            "Z",
            "ZERR",
            "SPECTYPE",
            "ZCAT_PRIMARY",
            "redshift_good",
            "good_pixel_fraction",
            "spectrum",
        ]
        spec_cat = lsdb.open_catalog(
            spec_url,
            search_filter=sfilter,
            columns=spec_cols,
            filters=[
                ("Z", ">=", config.MMU_Z_MIN),
                ("Z", "<=", config.MMU_Z_MAX),
                ("SPECTYPE", "==", "GALAXY"),
                ("ZCAT_PRIMARY", "==", True),
                ("redshift_good", "==", True),
            ],
        )

    matched = spec_cat.crossmatch(
        ls_cat,
        radius_arcsec=config.MMU_CROSSMATCH_RADIUS_ARCSEC,
        n_neighbors=1,
        suffixes=("_spec", "_ls"),
    )

    try:
        prov_cat = lsdb.open_catalog(
            config.HF_HATS_DESI_PROVABGS,
            search_filter=sfilter,
            columns=["ra", "dec", "LOG_MSTAR", "AVG_SFR"],
            error_empty_filter=False,
        )
        if prov_cat.npartitions > 0:
            matched = matched.crossmatch(
                prov_cat,
                radius_arcsec=config.MMU_CROSSMATCH_RADIUS_ARCSEC,
                n_neighbors=1,
                suffixes=("", "_prov"),
                how="left",
            )
    except Exception:  # noqa: BLE001
        pass

    df_raw = matched.compute()
    if df_raw.empty:
        empty_df = pd.DataFrame()
        return (
            empty_df,
            np.zeros((0, config.MODEL_IMAGE_SIZE, config.MODEL_IMAGE_SIZE, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, config.SPEC_NUM_BINS), dtype=np.float16),
            np.zeros((0, config.SPEC_NUM_BINS), dtype=bool),
        )

    # Keep exact Order-4 tile membership after box/MOC query
    ra_col = "ra_ls" if "ra_ls" in df_raw.columns else "ra"
    dec_col = "dec_ls" if "dec_ls" in df_raw.columns else "dec"
    hp4 = radec_to_healpix(df_raw[ra_col].to_numpy(), df_raw[dec_col].to_numpy())
    df_raw = df_raw.loc[hp4 == tile_id].reset_index(drop=True)

    if max_per_tile is not None and len(df_raw) > max_per_tile:
        df_raw = df_raw.sample(n=max_per_tile, random_state=config.SEED + tile_id).reset_index(drop=True)

    records: list[dict[str, Any]] = []
    rgb_list: list[np.ndarray] = []
    sigma_list: list[np.ndarray] = []
    spec_flux_list: list[np.ndarray] = []
    spec_mask_list: list[np.ndarray] = []
    first_err: str | None = None

    for idx in range(len(df_raw)):
        row = df_raw.iloc[idx].to_dict()
        z_val = float(_get_col(row, "Z_spec", "Z", "z", default=np.nan))
        if not (config.MMU_Z_MIN <= z_val <= config.MMU_Z_MAX):
            continue
        z_good = _get_col(row, "redshift_good_spec", "redshift_good")
        if z_good is not None and not bool(z_good):
            continue
        gpf = _get_col(row, "good_pixel_fraction_spec", "good_pixel_fraction")
        if gpf is not None and float(gpf) < config.MMU_MIN_GOOD_SPEC_FRAC:
            continue

        try:
            if not use_raw_flux and _get_col(row, "rgb_ls", "rgb") is not None:
                rgb_hwc, sky_sig = _extract_rgb_cutout(row)
            else:
                flux_grz, ivar_grz, mask_grz = _extract_grz_cube(row)
                clean_grz, sky_sig = sanitize_and_crop_cutout(flux_grz, ivar_grz, mask_grz)
                rgb_01 = lupton_asinh_rgb(clean_grz)
                rgb_hwc = np.clip(np.rint(np.transpose(rgb_01, (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)
            lam_obs, spec_flx, spec_ivr, spec_msk = _extract_spectrum_arrays(row)
            spec_scaled, spec_valid, valid_frac, accepted = resample_spectrum(
                lam_obs, spec_flx, spec_ivr, spec_msk
            )
            if not accepted:
                continue
            q_info = compute_spectroscopic_quenching_indices(
                lam_obs, spec_flx, spec_ivr, z_val, mask_obs=spec_msk
            )
        except Exception as exc:  # noqa: BLE001
            if first_err is None:
                first_err = f"{type(exc).__name__}: {exc}"
            continue

        obj_id_raw = _get_col(row, "object_id_ls", "object_id", "TARGETID_spec", "TARGETID", default=f"tile{tile_id}_{idx}")
        obj_id = str(obj_id_raw).replace("/", "_").replace(" ", "_")

        log_mstar_raw = _get_col(row, "LOG_MSTAR_prov", "LOG_MSTAR")
        avg_sfr_raw = _get_col(row, "AVG_SFR_prov", "AVG_SFR")

        records.append(
            {
                "obj_id": obj_id,
                "ra": float(row[ra_col]),
                "dec": float(row[dec_col]),
                "healpix_id": int(tile_id),
                "z": z_val,
                "z_err": float(_get_col(row, "ZERR_spec", "ZERR", default=np.nan)),
                "flux_r": float(_get_col(row, "FLUX_R_ls", "FLUX_R", default=np.nan)),
                "ebv": float(_get_col(row, "EBV_ls", "EBV", default=0.0)),
                "shape_r": float(_get_col(row, "SHAPE_R_ls", "SHAPE_R", default=np.nan)),
                "shape_e1": float(_get_col(row, "SHAPE_E1_ls", "SHAPE_E1", default=np.nan)),
                "shape_e2": float(_get_col(row, "SHAPE_E2_ls", "SHAPE_E2", default=np.nan)),
                "log_mstar": float(log_mstar_raw) if log_mstar_raw is not None and pd.notna(log_mstar_raw) else float("nan"),
                "avg_sfr": float(avg_sfr_raw) if avg_sfr_raw is not None and pd.notna(avg_sfr_raw) else float("nan"),
                "spec_valid_frac": float(valid_frac),
                "dn4000": q_info["dn4000"],
                "ew_halpha_a": q_info["ew_halpha_a"],
                "is_quenched_spec": q_info["is_quenched_spec"],
                "quench_valid": q_info["quench_valid"],
            }
        )
        rgb_list.append(rgb_hwc)
        sigma_list.append(sky_sig)
        spec_flux_list.append(spec_scaled.astype(np.float16))
        spec_mask_list.append(spec_valid)

    if len(df_raw) > 0 and not records:
        raise RuntimeError(
            f"Tile {tile_id}: parsed 0/{len(df_raw)} matched galaxies (first error: {first_err})"
        )

    df_out = pd.DataFrame(records)
    rgb_arr = np.stack(rgb_list, axis=0) if rgb_list else np.zeros((0, 128, 128, 3), dtype=np.uint8)
    sigma_arr = np.stack(sigma_list, axis=0) if sigma_list else np.zeros((0, 3), dtype=np.float32)
    sflux_arr = np.stack(spec_flux_list, axis=0) if spec_flux_list else np.zeros((0, config.SPEC_NUM_BINS), dtype=np.float16)
    smask_arr = np.stack(spec_mask_list, axis=0) if spec_mask_list else np.zeros((0, config.SPEC_NUM_BINS), dtype=bool)

    # Atomic tile checkpoint write
    tile_dir.mkdir(parents=True, exist_ok=True)
    tmp_cat = tile_dir / f".tile_{tile_id}.parquet.tmp"
    df_out.to_parquet(tmp_cat, index=False, compression="zstd")
    os.replace(tmp_cat, cat_path)

    tmp_npz = tile_dir / f".tile_{tile_id}.npz"
    np.savez(
        tmp_npz,
        rgb_uint8=rgb_arr,
        sky_sigma=sigma_arr,
        spec_flux_f16=sflux_arr,
        spec_valid_mask=smask_arr,
    )
    os.replace(tmp_npz, arr_path)
    done_marker.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    return df_out, rgb_arr, sigma_arr, sflux_arr, smask_arr


def _curate_tile_worker(args: tuple[int, str, int | None, bool, bool]) -> tuple[int, int, float]:
    """Worker entrypoint for parallel per-tile curation (persists checkpoint to disk)."""
    tid, tile_dir_str, max_per_tile, use_sdss_fallback, use_raw_flux = args
    t0 = time.perf_counter()
    df_t, _, _, _, _ = _curate_single_tile_lsdb(
        tid,
        tile_dir=Path(tile_dir_str),
        max_per_tile=max_per_tile,
        use_sdss_fallback=use_sdss_fallback,
        use_raw_flux=use_raw_flux,
    )
    return tid, int(len(df_t)), float(time.perf_counter() - t0)


def curate_mmu_dataset(
    work_dir: str | Path | None = None,
    tiles: tuple[int, ...] | list[int] | None = None,
    max_per_tile: int | None = None,
    use_sdss_fallback: bool = False,
    use_raw_flux: bool = False,
    tile_workers: int = 1,
) -> dict[str, Any]:
    """Curate cross-matched Legacy Survey + DESI + PROVABGS across contiguous HEALPix tiles."""
    dirs = config.get_work_subdirs(work_dir)
    out_dir = dirs["curated"] / "mmu"
    tile_dir = out_dir / "tiles"
    graph_dir = out_dir / "cosmic_web_graphs"
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    active_tiles = tuple(tiles) if tiles is not None else config.ALL_ACTIVE_HEALPIX_TILES
    if tile_workers > 1 and len(active_tiles) > 1:
        tasks = [
            (tid, str(tile_dir), max_per_tile, use_sdss_fallback, use_raw_flux)
            for tid in active_tiles
        ]
        done_count = 0
        with ProcessPoolExecutor(max_workers=tile_workers) as ex:
            futs = [ex.submit(_curate_tile_worker, t) for t in tasks]
            for fut in as_completed(futs):
                tid, nrows, sec = fut.result()
                done_count += 1
                print(
                    f"[mmu_loader] Tile {done_count}/{len(active_tiles)} (hp4={tid}): "
                    f"{nrows} galaxies curated in {sec:.1f}s",
                    flush=True,
                )

    dfs, rgbs, sigs, sfluxes, smasks = [], [], [], [], []
    for i, tid in enumerate(active_tiles, start=1):
        t0 = time.perf_counter()
        df_t, rgb_t, sig_t, sf_t, sm_t = _curate_single_tile_lsdb(
            tid,
            tile_dir=tile_dir,
            max_per_tile=max_per_tile,
            use_sdss_fallback=use_sdss_fallback,
            use_raw_flux=use_raw_flux,
        )
        if tile_workers <= 1:
            print(
                f"[mmu_loader] Tile {i}/{len(active_tiles)} (hp4={tid}): "
                f"{len(df_t)} galaxies curated in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        if not df_t.empty:
            dfs.append(df_t)
            rgbs.append(rgb_t)
            sigs.append(sig_t)
            sfluxes.append(sf_t)
            smasks.append(sm_t)

    if not dfs:
        raise RuntimeError(f"Zero MMU galaxies curated across tiles={active_tiles}")

    df_all = pd.concat(dfs, ignore_index=True)
    rgb_all = np.concatenate(rgbs, axis=0)
    sig_all = np.concatenate(sigs, axis=0)
    sflux_all = np.concatenate(sfluxes, axis=0)
    smask_all = np.concatenate(smasks, axis=0)

    # Deduplicate by obj_id deterministically (keep first)
    keep_mask = ~df_all["obj_id"].duplicated(keep="first").to_numpy()
    df_all = df_all.loc[keep_mask].reset_index(drop=True)
    rgb_all = rgb_all[keep_mask]
    sig_all = sig_all[keep_mask]
    sflux_all = sflux_all[keep_mask]
    smask_all = smask_all[keep_mask]

    # Assign strict Order-4 HEALPix splits
    splits, hp4 = assign_mmu_sky_split(df_all["ra"].to_numpy(), df_all["dec"].to_numpy())
    df_all["split"] = splits
    df_all["healpix_id"] = hp4

    train_mask = splits == "train"
    if not np.any(train_mask):
        # Single-tile dry-run fallback: fit stats on available rows while logging warning
        fit_mask = np.ones(len(df_all), dtype=bool)
    else:
        fit_mask = train_mask

    # Compute Train-fitted image & spectrum normalization stats
    ch_mean, ch_std = fit_image_norm_stats(rgb_all[fit_mask])
    mu_f, sigma_f = fit_spectrum_norm_stats(sflux_all[fit_mask], smask_all[fit_mask])

    # Compute Pillar 7 scalar node features with Train-fitted imputation medians
    _, train_medians = compute_gnn_scalar_features(
        df_all.loc[fit_mask, "flux_r"].to_numpy(),
        df_all.loc[fit_mask, "ebv"].to_numpy(),
        df_all.loc[fit_mask, "shape_r"].to_numpy(),
        df_all.loc[fit_mask, "shape_e1"].to_numpy(),
        df_all.loc[fit_mask, "shape_e2"].to_numpy(),
        df_all.loc[fit_mask, "z"].to_numpy(),
    )
    scalar_feats, _ = compute_gnn_scalar_features(
        df_all["flux_r"].to_numpy(),
        df_all["ebv"].to_numpy(),
        df_all["shape_r"].to_numpy(),
        df_all["shape_e1"].to_numpy(),
        df_all["shape_e2"].to_numpy(),
        df_all["z"].to_numpy(),
        impute_medians=train_medians,
    )
    for k, v in scalar_feats.items():
        df_all[k] = v

    # Interior volume-limited core flags and per-split 3D comoving Cosmic Web graphs
    split_tile_map = {
        "train": config.TRAIN_HEALPIX_TILES,
        "val": config.VAL_HEALPIX_TILES,
        "test": config.TEST_HEALPIX_TILES,
    }
    interior_mask = np.zeros(len(df_all), dtype=bool)
    edge_norm_stats: dict[str, Any] = {}

    for sp_name, sp_tiles in split_tile_map.items():
        sp_idx = np.flatnonzero(splits == sp_name)
        if sp_idx.size == 0:
            np.savez(
                graph_dir / f"{sp_name}_edges.npz",
                node_global_indices=sp_idx,
                edge_index=np.zeros((2, 0), dtype=np.int64),
                edge_attr=np.zeros((0, 4), dtype=np.float32),
                angular_sep_arcmin=np.zeros((0,), dtype=np.float32),
                comoving_dist_mpc=np.zeros((0,), dtype=np.float32),
                dv_kms=np.zeros((0,), dtype=np.float32),
            )
            continue

        interior_mask[sp_idx] = compute_interior_core_mask(
            df_all.loc[sp_idx, "ra"].to_numpy(),
            df_all.loc[sp_idx, "dec"].to_numpy(),
            df_all.loc[sp_idx, "z"].to_numpy(),
            split_tiles=sp_tiles,
        )
        g = build_cosmic_web_edges(
            df_all.loc[sp_idx, "ra"].to_numpy(),
            df_all.loc[sp_idx, "dec"].to_numpy(),
            df_all.loc[sp_idx, "z"].to_numpy(),
            df_all.loc[sp_idx, "abs_mag_r"].to_numpy(),
        )
        if sp_name == "train" and g["edge_attr"].shape[0] > 0:
            edge_norm_stats = {
                "edge_attr_mean": [float(x) for x in g["edge_attr"].mean(axis=0)],
                "edge_attr_std": [float(max(x, 1e-6)) for x in g["edge_attr"].std(axis=0)],
            }
        np.savez(
            graph_dir / f"{sp_name}_edges.npz",
            node_global_indices=sp_idx,
            **g,
        )

    df_all["is_interior_core"] = interior_mask
    df_all["row_idx"] = np.arange(len(df_all), dtype=np.int32)

    # Save flat memory-mappable NumPy arrays + Zstd Parquet catalog
    df_all.to_parquet(out_dir / "mmu_catalog.parquet", index=False, compression="zstd")
    np.save(out_dir / "mmu_rgb_uint8.npy", rgb_all)
    np.save(out_dir / "mmu_sky_sigma.npy", sig_all)
    np.save(out_dir / "mmu_spec_flux_f16.npy", sflux_all)
    np.save(out_dir / "mmu_spec_valid_mask.npy", smask_all)

    norm_stats = {
        "image_channel_mean": ch_mean,
        "image_channel_std": ch_std,
        "spec_mu_f": mu_f,
        "spec_sigma_f": sigma_f,
        "gnn_scalar_impute_medians": train_medians,
        "gnn_scalar_stats": {
            col: {
                "mean": float(df_all.loc[fit_mask, col].mean()),
                "std": float(max(df_all.loc[fit_mask, col].std(), 1e-6)),
            }
            for col in ("abs_mag_r", "log_shape_r_kpc", "ellipticity", "z")
        },
        **edge_norm_stats,
    }
    (out_dir / "mmu_norm_stats.json").write_text(json.dumps(norm_stats, indent=2) + "\n", encoding="utf-8")

    provenance = {
        "curated_at_utc": datetime.now(timezone.utc).isoformat(),
        "legacysurvey_repo": config.HF_HATS_LEGACYSURVEY,
        "legacysurvey_sha": _resolve_hf_dataset_sha(config.HF_HATS_LEGACYSURVEY),
        "spectra_repo": config.HF_HATS_SDSS_DR17_FALLBACK if use_sdss_fallback else config.HF_HATS_DESI_DR1,
        "spectra_sha": _resolve_hf_dataset_sha(
            config.HF_HATS_SDSS_DR17_FALLBACK if use_sdss_fallback else config.HF_HATS_DESI_DR1
        ),
        "provabgs_repo": config.HF_HATS_DESI_PROVABGS,
        "provabgs_sha": _resolve_hf_dataset_sha(config.HF_HATS_DESI_PROVABGS),
        "tiles_processed": list(active_tiles),
        "total_rows": int(len(df_all)),
        "split_counts": {k: int(np.sum(splits == k)) for k in ("train", "val", "test")},
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate real Multimodal Universe DESI + Legacy Survey galaxies.")
    parser.add_argument("--work-dir", type=str, default=None, help="Override COSMOSIGHT_WORK_DIR.")
    parser.add_argument("--tiles", type=int, nargs="+", default=None, help="Subset of Order-4 HEALPix tile IDs.")
    parser.add_argument("--max-per-tile", type=int, default=None, help="Optional cap per tile (e.g. 10 for dry-run).")
    parser.add_argument("--sdss-fallback", action="store_true", help="Use SDSS DR17 HATS fallback instead of DESI DR1.")
    parser.add_argument("--use-raw-flux", action="store_true", help="Stream full raw float32 image flux+ivar instead of DR10 rgb PNG.")
    parser.add_argument("--tile-workers", type=int, default=1, help="Parallel tile worker processes (e.g. 3 on Colab High-RAM).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = curate_mmu_dataset(
        work_dir=args.work_dir,
        tiles=args.tiles,
        max_per_tile=args.max_per_tile,
        use_sdss_fallback=args.sdss_fallback,
        use_raw_flux=args.use_raw_flux,
        tile_workers=args.tile_workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
