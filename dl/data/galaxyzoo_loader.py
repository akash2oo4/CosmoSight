"""Real Galaxy10 DECaLS (``UniverseTBD/mmu_gz10``) morphology dataset loader.

Enforces:
- Exact 128x128 center crop from 256x256 DECaLS cutouts (33.54" FOV matching Legacy Survey
  with zero interpolation blur).
- Zero cross-catalog sky leakage via :func:`dl.data.splits.assign_gz10_sky_splits`
  (galaxies inside MMU Train/Val/Test tiles are forced into matching splits; Guard Band
  galaxies are dropped; remaining sky partitioned by Order-3 HEALPix tiles).
- Optional all-sky ``GZ10-Test ∩ DESI-DR1`` cross-match for Pillar 5's 3-signal anomaly
  enrichment benchmark (``AEF@1%`` / ``AEF@5%``).

Headless CLI (colab-mcp or local):
    python -m dl.data.galaxyzoo_loader --work-dir /content/cosmosight_work
    python -m dl.data.galaxyzoo_loader --work-dir /tmp/cs_dry --dry-run-limit 20 --no-desi-match
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from dl import config
from dl.data.splits import assign_gz10_sky_splits
from dl.data.transforms import center_crop_rgb, resample_spectrum


def _resolve_hf_sha(repo_id: str) -> str:
    clean = repo_id.replace("hf://datasets/", "").split("@")[0]
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415

        return str(HfApi(token=config.get_hf_token()).dataset_info(clean).sha or "unknown")
    except Exception as exc:  # noqa: BLE001
        return f"unresolved:{type(exc).__name__}"


def _decode_rgb_cutout(raw_img: Any) -> np.ndarray:
    """Decode PNG/JPEG bytes, PIL image, or ndarray to ``uint8[H, W, 3]``."""
    if isinstance(raw_img, (bytes, bytearray)):
        with Image.open(io.BytesIO(raw_img)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    if isinstance(raw_img, dict) and "bytes" in raw_img and raw_img["bytes"] is not None:
        with Image.open(io.BytesIO(raw_img["bytes"])) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    if isinstance(raw_img, Image.Image):
        return np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(raw_img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr * (255.0 if arr.max() <= 1.0 else 1.0)), 0, 255).astype(np.uint8)
    return arr


def _load_gz10_dataframe(dry_run_limit: int | None = None) -> tuple[pd.DataFrame, str]:
    """Load real Galaxy10 DECaLS rows with ``(ra, dec, label, rgb_image)``.

    Tries:
      1. ``lsdb.open_catalog("hf://datasets/UniverseTBD/mmu_gz10@main")`` (Colab HATS path).
      2. Direct Parquet streaming from ``UniverseTBD/mmu_gz10`` via ``huggingface_hub`` + ``pyarrow``
         (lightweight local path requiring zero ``lsdb``).
      3. Fallback ``mwalmsley/galaxy10_decals`` via ``datasets``.
    """
    # Strategy 1: LSDB HATS (when installed and full run)
    if dry_run_limit is None:
        try:
            import lsdb  # noqa: PLC0415

            cat = lsdb.open_catalog(config.HF_HATS_GZ10)
            df = cat.compute().reset_index(drop=True)
            return df, config.HF_HATS_GZ10
        except Exception:  # noqa: BLE001
            pass

    # Strategy 2: Lightweight direct Parquet read from UniverseTBD/mmu_gz10
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415
        from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415

        repo_id = "UniverseTBD/mmu_gz10"
        api = HfApi(token=config.get_hf_token())
        files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet") and "dataset/" in f]
        if not files:
            files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet") and "metadata" not in f]

        dfs: list[pd.DataFrame] = []
        collected = 0
        for rel_path in sorted(files):
            local_pq = hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", token=config.get_hf_token())
            table = pq.read_table(local_pq)
            df_part = table.to_pandas()
            if dry_run_limit is not None:
                need = dry_run_limit - collected
                df_part = df_part.iloc[:need]
            dfs.append(df_part)
            collected += len(df_part)
            if dry_run_limit is not None and collected >= dry_run_limit:
                break
        if dfs:
            return pd.concat(dfs, ignore_index=True), config.HF_HATS_GZ10
    except Exception:  # noqa: BLE001
        pass

    # Strategy 3: Verified HF Datasets fallback
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset(config.HF_GZ10_FALLBACK, split="train", streaming=dry_run_limit is not None)
    if dry_run_limit is not None:
        rows = [row for _, row in zip(range(dry_run_limit), ds, strict=False)]
        return pd.DataFrame(rows), config.HF_GZ10_FALLBACK
    return ds.to_pandas(), config.HF_GZ10_FALLBACK


def _normalize_gz10_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize column names across ``UniverseTBD/mmu_gz10`` and ``mwalmsley/galaxy10_decals``."""
    col_map: dict[str, str] = {}
    for cand in ("ra", "RA"):
        if cand in df.columns:
            col_map[cand] = "ra"
            break
    for cand in ("dec", "DEC", "Dec"):
        if cand in df.columns:
            col_map[cand] = "dec"
            break
    for cand in ("gz10_label", "label", "ans"):
        if cand in df.columns:
            col_map[cand] = "label"
            break
    for cand in ("rgb_image", "image", "img"):
        if cand in df.columns:
            col_map[cand] = "rgb_image"
            break
    for cand in ("redshift", "z", "Z"):
        if cand in df.columns:
            col_map[cand] = "redshift"
            break

    df_norm = df.rename(columns=col_map).copy()
    required = {"ra", "dec", "label", "rgb_image"}
    missing = required - set(df_norm.columns)
    if missing:
        raise ValueError(f"Galaxy10 dataframe missing required columns {missing}; found {list(df.columns)}")
    return df_norm


def _crossmatch_gz10_test_with_desi(df_test: pd.DataFrame, out_dir: Path) -> int:
    """Cross-match held-out GZ10 Test galaxies against DESI DR1 for 3-signal AEF@1%/5% eval."""
    try:
        import lsdb  # noqa: PLC0415
    except ImportError:
        return 0

    mmu_forbidden = set(config.TRAIN_HEALPIX_TILES) | set(config.VAL_HEALPIX_TILES) | set(config.ALL_GUARD_HEALPIX_TILES)
    safe_test = df_test.loc[~df_test["healpix_id"].isin(mmu_forbidden)].reset_index(drop=True)
    if safe_test.empty:
        return 0

    gz_cat = lsdb.from_dataframe(
        safe_test[["obj_id", "ra", "dec", "label", "healpix_id", "row_idx"]],
        ra_column="ra",
        dec_column="dec",
        catalog_name="gz10_test",
    )
    desi_cols = ["ra", "dec", "Z", "SPECTYPE", "ZCAT_PRIMARY", "redshift_good", "spectrum"]
    desi_filters = [
        ("Z", ">=", config.MMU_Z_MIN),
        ("Z", "<=", config.MMU_Z_MAX),
        ("SPECTYPE", "==", "GALAXY"),
        ("ZCAT_PRIMARY", "==", True),
        ("redshift_good", "==", True),
    ]
    search_filter = None
    try:
        from mocpy import MOC  # noqa: PLC0415

        unique_hp4 = np.unique(safe_test["healpix_id"].to_numpy(dtype=np.uint64))
        if unique_hp4.size > 0:
            moc = MOC.from_healpix_cells(
                ipix=unique_hp4,
                depth=np.full(unique_hp4.size, config.HEALPIX_ORDER, dtype=np.uint8),
                max_depth=config.HEALPIX_ORDER,
            )
            search_filter = lsdb.MOCSearch(moc)
    except Exception:  # noqa: BLE001
        search_filter = None

    desi_cat = lsdb.open_catalog(
        config.HF_HATS_DESI_DR1,
        search_filter=search_filter,
        columns=desi_cols,
        filters=desi_filters,
        error_empty_filter=False,
    )
    if desi_cat.npartitions == 0:
        return 0
    matched = gz_cat.crossmatch(
        desi_cat,
        radius_arcsec=config.MMU_CROSSMATCH_RADIUS_ARCSEC,
        n_neighbors=1,
        suffixes=("_gz", "_desi"),
    ).compute()

    if matched.empty:
        return 0

    rows, fluxes, masks = [], [], []
    for idx in range(len(matched)):
        row = matched.iloc[idx].to_dict()
        spec = row.get("spectrum_desi", row.get("spectrum"))
        if isinstance(spec, pd.DataFrame):
            lam = spec["lambda"].to_numpy() if "lambda" in spec.columns else None
            flx = spec["flux"].to_numpy() if "flux" in spec.columns else None
            ivr = spec["ivar"].to_numpy() if "ivar" in spec.columns else None
            msk = spec["mask"].to_numpy() if "mask" in spec.columns else None
        elif isinstance(spec, dict):
            lam, flx, ivr, msk = spec.get("lambda"), spec.get("flux"), spec.get("ivar"), spec.get("mask")
        else:
            lam = row.get("spectrum_desi.lambda", row.get("spectrum.lambda", row.get("spectrum_lambda")))
            flx = row.get("spectrum_desi.flux", row.get("spectrum.flux", row.get("spectrum_flux")))
            ivr = row.get("spectrum_desi.ivar", row.get("spectrum.ivar", row.get("spectrum_ivar")))
            msk = row.get("spectrum_desi.mask", row.get("spectrum.mask", row.get("spectrum_mask")))
        if lam is None or flx is None or ivr is None:
            continue
        sf, sm, _, ok = resample_spectrum(lam, flx, ivr, msk)
        if not ok:
            continue
        rows.append(
            {
                "obj_id": str(row["obj_id_gz"] if "obj_id_gz" in row else row["obj_id"]),
                "gz10_row_idx": int(row["row_idx_gz"] if "row_idx_gz" in row else row["row_idx"]),
                "ra": float(row["ra_gz"] if "ra_gz" in row else row["ra"]),
                "dec": float(row["dec_gz"] if "dec_gz" in row else row["dec"]),
                "label": int(row["label_gz"] if "label_gz" in row else row["label"]),
                "z_desi": float(row.get("Z", row.get("Z_desi", np.nan))),
            }
        )
        fluxes.append(sf.astype(np.float16))
        masks.append(sm)

    if not rows:
        return 0

    pd.DataFrame(rows).to_parquet(out_dir / "gz10_test_with_spectra.parquet", index=False, compression="zstd")
    np.save(out_dir / "gz10_test_spectra_f16.npy", np.stack(fluxes, axis=0))
    np.save(out_dir / "gz10_test_spectra_mask.npy", np.stack(masks, axis=0))
    return len(rows)


def curate_gz10_dataset(
    work_dir: str | Path | None = None,
    dry_run_limit: int | None = None,
    match_desi_test: bool = True,
) -> dict[str, Any]:
    """Curate real Galaxy10 DECaLS 128x128 center-cropped cutouts with zero-leakage splits."""
    dirs = config.get_work_subdirs(work_dir)
    out_dir = dirs["curated"] / "gz10"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw, source_used = _load_gz10_dataframe(dry_run_limit=dry_run_limit)
    df = _normalize_gz10_columns(df_raw)

    # Filter valid coordinates and valid labels 0..9
    valid = (
        df["ra"].notna()
        & df["dec"].notna()
        & df["label"].notna()
        & df["label"].between(0, len(config.GZ10_CLASS_NAMES) - 1)
    )
    df = df.loc[valid].reset_index(drop=True)

    cropped_imgs: list[np.ndarray] = []
    valid_rows: list[int] = []
    for idx in range(len(df)):
        try:
            img = _decode_rgb_cutout(df.at[idx, "rgb_image"])
            if img.shape[0] < config.MODEL_IMAGE_SIZE or img.shape[1] < config.MODEL_IMAGE_SIZE:
                continue
            crop = center_crop_rgb(img, target_size=config.MODEL_IMAGE_SIZE)
            cropped_imgs.append(np.ascontiguousarray(crop, dtype=np.uint8))
            valid_rows.append(idx)
        except Exception:  # noqa: BLE001
            continue

    if not cropped_imgs:
        raise RuntimeError("No valid Galaxy10 DECaLS cutouts decoded")

    df = df.iloc[valid_rows].reset_index(drop=True)
    rgb_all = np.stack(cropped_imgs, axis=0)

    ra = df["ra"].to_numpy(dtype=np.float64)
    dec = df["dec"].to_numpy(dtype=np.float64)
    labels = df["label"].to_numpy(dtype=np.int64)
    splits, hp4, hp3 = assign_gz10_sky_splits(ra, dec, labels, seed=config.SEED)

    out_df = pd.DataFrame(
        {
            "row_idx": np.arange(len(df), dtype=np.int32),
            "obj_id": [f"gz10_{i:05d}" for i in range(len(df))],
            "ra": ra,
            "dec": dec,
            "healpix_id": hp4,
            "healpix_order3": hp3,
            "label": labels.astype(np.int32),
            "label_name": [config.GZ10_CLASS_NAMES[int(y)] for y in labels],
            "redshift": df["redshift"].to_numpy(dtype=np.float32) if "redshift" in df.columns else np.full(len(df), np.nan, dtype=np.float32),
            "split": splits,
        }
    )

    out_df.to_parquet(out_dir / "gz10_catalog.parquet", index=False, compression="zstd")
    np.save(out_dir / "gz10_rgb_uint8.npy", rgb_all)

    desi_matched_count = 0
    if match_desi_test and dry_run_limit is None:
        desi_matched_count = _crossmatch_gz10_test_with_desi(
            out_df.loc[out_df["split"] == "test"], out_dir=out_dir
        )

    provenance = {
        "curated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": source_used,
        "source_sha": _resolve_hf_sha(source_used),
        "total_rows": int(len(out_df)),
        "crop_size": config.MODEL_IMAGE_SIZE,
        "split_counts": {k: int(np.sum(splits == k)) for k in ("train", "val", "test", "dropped")},
        "gz10_test_desi_matched_rows": int(desi_matched_count),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate real Galaxy10 DECaLS morphology cutouts.")
    parser.add_argument("--work-dir", type=str, default=None, help="Override COSMOSIGHT_WORK_DIR.")
    parser.add_argument("--dry-run-limit", type=int, default=None, help="Limit rows for fast smoke run.")
    parser.add_argument("--no-desi-match", action="store_true", help="Skip GZ10-Test x DESI DR1 cross-match.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = curate_gz10_dataset(
        work_dir=args.work_dir,
        dry_run_limit=args.dry_run_limit,
        match_desi_test=not args.no_desi_match,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
