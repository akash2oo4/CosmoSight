"""Bulk real NASA TESS FFI 200-second exoplanet light-curve loader.

Eliminates sequential MAST ``lightkurve`` HTTP loops completely:
- Streams/loads real TESS-SPOC 200s light curves from ``nyu-planet-finders/tess-ffi-200s-train``.
- Archives 2 bulk NASA Exoplanet Archive TAP CSVs (``toi`` + ``pscomppars``) strictly for
  display metadata & provenance (recording SHA256 + timestamp).
- Strips upstream repeat-padding at ``n_real``, resolves multi-sector ``tic_id`` label
  conflicts with priority ``0 (Confirmed Exoplanet) > 1 (Eclipsing Binary) > 2 (Non-Transit / FP)``.
- Runs ONE identical parallelized label-blind BLS periodogram across ALL 3 classes so
  sequence models cannot shortcut exact catalog ephemerides vs. fallback folding.
- Splits 70/15/15 strictly by ``tic_id`` and selects all 250 showcase light curves directly
  from ``split == "test"``.

Headless CLI (colab-mcp or local):
    python -m dl.data.tess_loader --work-dir /content/cosmosight_work
    python -m dl.data.tess_loader --work-dir /tmp/cs_dry --dry-run-limit 12 --fast-numpy-bls
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dl import config
from dl.data.splits import assign_star_id_splits
from dl.data.transforms import build_dual_view_lightcurve


def _resolve_hf_sha(repo_id: str) -> str:
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415

        return str(HfApi(token=config.get_hf_token()).dataset_info(repo_id).sha or "unknown")
    except Exception as exc:  # noqa: BLE001
        return f"unresolved:{type(exc).__name__}"


def _fetch_nasa_tap_csv(query: str, dest: Path, timeout_s: int = 45) -> dict[str, Any]:
    """Download one bulk NASA Exoplanet Archive TAP CSV and record its SHA256."""
    if dest.exists() and dest.stat().st_size > 128:
        raw = dest.read_bytes()
        return {
            "path": str(dest),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "cached": True,
        }

    url = f"{config.NASA_TAP_URL}?query={urllib.parse.quote(query)}&format=csv"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            raw = resp.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return {
            "path": str(dest),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "cached": False,
        }
    except Exception as exc:  # noqa: BLE001
        return {"path": str(dest), "error": f"{type(exc).__name__}: {exc}"}


def fetch_nasa_tap_metadata(tap_dir: Path) -> tuple[dict[int, dict[str, float]], dict[str, Any]]:
    """Fetch bulk ``toi`` and ``pscomppars`` tables for star/planet display metadata.

    NOTE: These ephemerides are NEVER used to selectively fold planets during training
    (which would leak labels vs. blind BLS). They populate display metadata such as
    ``stellar_teff_k``, ``radius_ratio``, and diagnostic reference periods.
    """
    toi_q = (
        "select tid,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_teff "
        "from toi where tid is not null"
    )
    ps_q = (
        "select tic_id,pl_orbper,pl_tranmid,pl_trandur,pl_ratror,st_teff "
        "from pscomppars where tic_id is not null"
    )

    toi_meta = _fetch_nasa_tap_csv(toi_q, tap_dir / "nasa_tap_toi.csv")
    ps_meta = _fetch_nasa_tap_csv(ps_q, tap_dir / "nasa_tap_pscomppars.csv")

    lookup: dict[int, dict[str, float]] = {}

    if (tap_dir / "nasa_tap_toi.csv").exists():
        df_toi = pd.read_csv(tap_dir / "nasa_tap_toi.csv", comment="#")
        for row in df_toi.itertuples(index=False):
            try:
                tid = int(row.tid)
            except Exception:  # noqa: BLE001
                continue
            entry = lookup.setdefault(tid, {})
            if pd.notna(getattr(row, "pl_orbper", np.nan)):
                entry["tap_period_days"] = float(row.pl_orbper)
            if pd.notna(getattr(row, "pl_tranmid", np.nan)):
                t0 = float(row.pl_tranmid)
                entry["tap_t0_btjd"] = t0 - 2457000.0 if t0 > 2400000.0 else t0
            if pd.notna(getattr(row, "pl_trandurh", np.nan)):
                entry["tap_duration_days"] = float(row.pl_trandurh) / 24.0
            if pd.notna(getattr(row, "pl_trandep", np.nan)):
                entry["tap_depth_ppm"] = float(row.pl_trandep)
            if pd.notna(getattr(row, "st_teff", np.nan)):
                entry["stellar_teff_k"] = float(row.st_teff)

    if (tap_dir / "nasa_tap_pscomppars.csv").exists():
        df_ps = pd.read_csv(tap_dir / "nasa_tap_pscomppars.csv", comment="#")
        for row in df_ps.itertuples(index=False):
            raw_tic = str(getattr(row, "tic_id", "")).strip()
            if not raw_tic.upper().startswith("TIC"):
                continue
            try:
                tid = int(raw_tic.upper().replace("TIC", "").strip())
            except ValueError:
                continue
            entry = lookup.setdefault(tid, {})
            if pd.notna(getattr(row, "pl_ratror", np.nan)):
                entry["radius_ratio"] = float(row.pl_ratror)
            if pd.notna(getattr(row, "st_teff", np.nan)) and "stellar_teff_k" not in entry:
                entry["stellar_teff_k"] = float(row.st_teff)
            if pd.notna(getattr(row, "pl_orbper", np.nan)) and "tap_period_days" not in entry:
                entry["tap_period_days"] = float(row.pl_orbper)
            if pd.notna(getattr(row, "pl_tranmid", np.nan)) and "tap_t0_btjd" not in entry:
                t0 = float(row.pl_tranmid)
                entry["tap_t0_btjd"] = t0 - 2457000.0 if t0 > 2400000.0 else t0

    return lookup, {"toi": toi_meta, "pscomppars": ps_meta, "matched_tic_entries": len(lookup)}


def _map_raw_label(raw_label: Any) -> int:
    """Map raw string/int TESS labels to canonical ``{0: Planet, 1: EB, 2: Non-Transit / FP}``."""
    if isinstance(raw_label, (int, np.integer)):
        iv = int(raw_label)
        if iv in (0, 1, 2):
            return iv
    key = str(raw_label).strip().lower().replace(" ", "_").replace("-", "_")
    if key in config.LC_LABEL_MAP:
        return config.LC_LABEL_MAP[key]
    if "planet" in key or "cp" == key or "kp" == key:
        return 0
    if "eb" in key or "eclips" in key:
        return 1
    return 2


def _load_tess_bulk_dataframe(dry_run_limit: int | None = None) -> tuple[pd.DataFrame, str]:
    """Load real TESS FFI 200s curves from ``nyu-planet-finders/tess-ffi-200s-train``."""
    # Lightweight direct Parquet path works both locally (no `datasets` needed) and on Colab
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415
        from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415

        repo_id = config.HF_TESS_BULK
        api = HfApi(token=config.get_hf_token())
        files = sorted(
            f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")
        )
        dfs: list[pd.DataFrame] = []
        collected = 0
        for rel_path in files:
            local_pq = hf_hub_download(
                repo_id=repo_id, filename=rel_path, repo_type="dataset", token=config.get_hf_token()
            )
            df_part = pq.read_table(local_pq).to_pandas()
            if dry_run_limit is not None:
                need = dry_run_limit - collected
                df_part = df_part.iloc[:need]
            dfs.append(df_part)
            collected += len(df_part)
            if dry_run_limit is not None and collected >= dry_run_limit:
                break
        if dfs:
            return pd.concat(dfs, ignore_index=True), repo_id
    except Exception:  # noqa: BLE001
        pass

    # Fallback via HF datasets library
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset(config.HF_TESS_BULK, split="train", streaming=dry_run_limit is not None)
    if dry_run_limit is not None:
        rows = [r for _, r in zip(range(dry_run_limit), ds, strict=False)]
        return pd.DataFrame(rows), config.HF_TESS_BULK
    return ds.to_pandas(), config.HF_TESS_BULK


def _resolve_star_labels_and_subsample(
    df: pd.DataFrame,
    target_eb: int = 4000,
    target_non_transit: int = 5885,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Resolve multi-sector ``tic_id`` label conflicts (``0 > 1 > 2``) and deterministically
    subsample EBs and non-transits strictly at the star level.
    """
    out = df.copy()
    out = out.loc[out["tic_id"].notna()].reset_index(drop=True)
    out["tic_id"] = out["tic_id"].astype(np.int64)
    out["raw_label_id"] = [_map_raw_label(v) for v in out["label"]]

    # Priority 0 (Planet) > 1 (EB) > 2 (Non-Transit / FP) per unique tic_id
    star_priority = out.groupby("tic_id")["raw_label_id"].min()
    out["label_id"] = out["tic_id"].map(star_priority).astype(np.int32)

    rng = np.random.default_rng(seed)
    keep_frames = [out.loc[out["label_id"] == 0]]  # keep 100% of confirmed planets

    for cls_id, cap in ((1, target_eb), (2, target_non_transit)):
        sub = out.loc[out["label_id"] == cls_id]
        if len(sub) <= cap:
            keep_frames.append(sub)
            continue
        stars = sub["tic_id"].unique().copy()
        rng.shuffle(stars)
        selected_stars: list[int] = []
        total = 0
        counts = sub.groupby("tic_id").size().to_dict()
        for sid in stars:
            selected_stars.append(int(sid))
            total += int(counts[sid])
            if total >= cap:
                break
        keep_frames.append(sub.loc[sub["tic_id"].isin(selected_stars)])

    merged = pd.concat(keep_frames, ignore_index=True)
    return merged


def _process_one_lightcurve(task: tuple[int, np.ndarray, float, float, int, bool]) -> tuple[int, dict[str, Any] | None]:
    """Worker entrypoint for parallel label-blind BLS + dual-view construction."""
    idx, flux_raw, t_start, t_end, n_real, use_astropy_bls = task
    try:
        res = build_dual_view_lightcurve(
            flux_raw=flux_raw,
            t_start=t_start,
            t_end=t_end,
            n_real=n_real,
            use_astropy_bls=use_astropy_bls,
        )
        return idx, res
    except Exception:  # noqa: BLE001
        return idx, None


def curate_tess_dataset(
    work_dir: str | Path | None = None,
    dry_run_limit: int | None = None,
    fast_numpy_bls: bool = False,
    max_workers: int | None = None,
    skip_tap: bool = False,
) -> dict[str, Any]:
    """Curate real bulk TESS 200s light curves with label-blind BLS and strict ``tic_id`` splits."""
    dirs = config.get_work_subdirs(work_dir)
    out_dir = dirs["curated"] / "tess"
    tap_dir = out_dir / "nasa_tap"
    out_dir.mkdir(parents=True, exist_ok=True)

    tap_lookup: dict[int, dict[str, float]] = {}
    tap_prov: dict[str, Any] = {"skipped": skip_tap}
    if not skip_tap:
        tap_lookup, tap_prov = fetch_nasa_tap_metadata(tap_dir)

    df_raw, source_used = _load_tess_bulk_dataframe(dry_run_limit=dry_run_limit)
    if dry_run_limit is None:
        df = _resolve_star_labels_and_subsample(df_raw, seed=config.SEED)
    else:
        df = _resolve_star_labels_and_subsample(
            df_raw, target_eb=dry_run_limit, target_non_transit=dry_run_limit, seed=config.SEED
        )

    use_astropy = not fast_numpy_bls
    tasks: list[tuple[int, np.ndarray, float, float, int, bool]] = []
    resolved_n_real: dict[int, int] = {}
    has_n_real = "n_real" in df.columns
    has_t_start = "t_start" in df.columns
    has_t_end = "t_end" in df.columns

    for i in range(len(df)):
        raw_flux = df.at[i, "flux"]
        if raw_flux is None:
            continue
        flux_arr = np.asarray(raw_flux, dtype=np.float32)
        if flux_arr.ndim != 1 or flux_arr.size < 50:
            continue

        n_real_val = df.at[i, "n_real"] if has_n_real else None
        if n_real_val is not None and pd.notna(n_real_val) and np.isfinite(float(n_real_val)) and int(float(n_real_val)) >= 50:
            n_real_int = min(int(float(n_real_val)), int(flux_arr.size))
        else:
            n_real_int = int(flux_arr.size)

        ts_val = df.at[i, "t_start"] if has_t_start else None
        te_val = df.at[i, "t_end"] if has_t_end else None
        if (
            ts_val is not None
            and te_val is not None
            and pd.notna(ts_val)
            and pd.notna(te_val)
            and np.isfinite(float(ts_val))
            and np.isfinite(float(te_val))
            and float(te_val) > float(ts_val)
        ):
            t_start_f, t_end_f = float(ts_val), float(te_val)
        else:
            # Exact 200-second TESS FFI cadence fallback when timestamp metadata is NaN
            t_start_f, t_end_f = 0.0, float(n_real_int) * (200.0 / 86400.0)

        resolved_n_real[i] = n_real_int
        tasks.append((i, flux_arr, t_start_f, t_end_f, n_real_int, use_astropy))

    workers = max_workers if max_workers is not None else min(4, max(1, (len(tasks) // 8) or 1))
    results: list[tuple[int, dict[str, Any] | None]]
    if workers > 1 and len(tasks) >= 16:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_process_one_lightcurve, tasks, chunksize=8))
    else:
        results = [_process_one_lightcurve(t) for t in tasks]

    kept_rows: list[dict[str, Any]] = []
    g_views, g_masks, l_views, l_masks, g_phases, l_phases = [], [], [], [], [], []

    for idx, res in results:
        if res is None:
            continue
        tic_id = int(df.at[idx, "tic_id"])
        sec_raw = df.at[idx, "sector"] if "sector" in df.columns else None
        sector = int(float(sec_raw)) if (sec_raw is not None and pd.notna(sec_raw) and np.isfinite(float(sec_raw))) else 0
        lbl = int(df.at[idx, "label_id"])
        tap = tap_lookup.get(tic_id, {})

        # Compute approximate transit depth in ppm from local view dip if TAP unavailable
        local_center_dip = float(max(0.0, -np.min(res["local_view"])))
        depth_ppm = float(tap.get("tap_depth_ppm", local_center_dip * 500.0))

        kept_rows.append(
            {
                "star_id": f"TIC_{tic_id}",
                "tic_id": tic_id,
                "sector": sector,
                "mission": "TESS",
                "label": lbl,
                "true_label": config.LC_CLASS_NAMES[lbl],
                "tmag": float(df.at[idx, "tmag"]) if "tmag" in df.columns and pd.notna(df.at[idx, "tmag"]) else float("nan"),
                "n_real": int(resolved_n_real.get(idx, res["n_finite"])),
                "period_days": res["period_days"],
                "epoch_t0_btjd": res["t0_days"],
                "duration_hours": res["duration_days"] * 24.0,
                "transit_depth_ppm": depth_ppm,
                "bls_snr": res["bls_snr"],
                "radius_ratio": float(tap.get("radius_ratio", np.nan)),
                "stellar_teff_k": float(tap.get("stellar_teff_k", np.nan)),
                "tap_period_days": float(tap.get("tap_period_days", np.nan)),
            }
        )
        g_views.append(res["global_view"])
        g_masks.append((res["global_valid_mask"] > 0.5).astype(np.uint8))
        l_views.append(res["local_view"])
        l_masks.append((res["local_valid_mask"] > 0.5).astype(np.uint8))
        g_phases.append(res["global_phase"])
        l_phases.append(res["local_phase"])

    if not kept_rows:
        raise RuntimeError("Zero TESS light curves survived blind BLS preprocessing")

    df_out = pd.DataFrame(kept_rows)
    df_out["row_idx"] = np.arange(len(df_out), dtype=np.int32)
    splits = assign_star_id_splits(
        df_out["star_id"].to_numpy(), df_out["label"].to_numpy(), seed=config.SEED
    )
    df_out["split"] = splits

    # Select stratified showcase light curves strictly from split == "test"
    test_df = df_out.loc[df_out["split"] == "test"]
    rng = np.random.default_rng(config.SEED)
    showcase_indices: list[int] = []
    if not test_df.empty:
        per_class = max(1, config.LC_SHOWCASE_COUNT // 3)
        for cls_id in (0, 1, 2):
            cls_rows = test_df.loc[test_df["label"] == cls_id, "row_idx"].to_numpy()
            if cls_rows.size > 0:
                take = min(per_class, cls_rows.size)
                chosen = rng.choice(cls_rows, size=take, replace=False)
                showcase_indices.extend(int(x) for x in chosen)
        # Fill remaining slots up to LC_SHOWCASE_COUNT from remaining test rows
        remaining = np.setdiff1d(test_df["row_idx"].to_numpy(), np.array(showcase_indices, dtype=np.int32))
        extra = min(max(0, config.LC_SHOWCASE_COUNT - len(showcase_indices)), remaining.size)
        if extra > 0:
            showcase_indices.extend(int(x) for x in rng.choice(remaining, size=extra, replace=False))
    showcase_arr = np.array(sorted(showcase_indices), dtype=np.int32)

    df_out.to_parquet(out_dir / "tess_catalog.parquet", index=False, compression="zstd")
    np.save(out_dir / "tess_global_views_f32.npy", np.stack(g_views, axis=0))
    np.save(out_dir / "tess_global_masks_u8.npy", np.stack(g_masks, axis=0))
    np.save(out_dir / "tess_local_views_f32.npy", np.stack(l_views, axis=0))
    np.save(out_dir / "tess_local_masks_u8.npy", np.stack(l_masks, axis=0))
    np.save(out_dir / "tess_global_phase_f32.npy", np.stack(g_phases, axis=0))
    np.save(out_dir / "tess_local_phase_f32.npy", np.stack(l_phases, axis=0))
    np.save(out_dir / "tess_showcase_indices.npy", showcase_arr)

    lc_stats = {
        "norm_mode": config.LC_NORM_MODE,
        "global_bins": config.LC_GLOBAL_BINS,
        "local_bins": config.LC_LOCAL_BINS,
        "bls_engine": "numpy_blind_bls" if fast_numpy_bls else "astropy_blind_bls",
        "bls_min_period_d": config.LC_BLS_MIN_PERIOD_D,
        "bls_max_period_d": config.LC_BLS_MAX_PERIOD_D,
        "class_names": list(config.LC_CLASS_NAMES),
    }
    (out_dir / "lc_norm_stats.json").write_text(json.dumps(lc_stats, indent=2) + "\n", encoding="utf-8")

    provenance = {
        "curated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": source_used,
        "source_sha": _resolve_hf_sha(source_used),
        "nasa_tap": tap_prov,
        "total_rows": int(len(df_out)),
        "unique_stars": int(df_out["star_id"].nunique()),
        "split_counts": {k: int(np.sum(splits == k)) for k in ("train", "val", "test")},
        "class_counts": {int(k): int(v) for k, v in df_out["label"].value_counts().sort_index().items()},
        "showcase_test_count": int(showcase_arr.size),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate real bulk TESS exoplanet light curves.")
    parser.add_argument("--work-dir", type=str, default=None, help="Override COSMOSIGHT_WORK_DIR.")
    parser.add_argument("--dry-run-limit", type=int, default=None, help="Limit rows for fast smoke run.")
    parser.add_argument("--fast-numpy-bls", action="store_true", help="Use pure-NumPy blind BLS (fast dry-run).")
    parser.add_argument("--max-workers", type=int, default=None, help="Parallel worker processes.")
    parser.add_argument("--skip-tap", action="store_true", help="Skip NASA TAP metadata download.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = curate_tess_dataset(
        work_dir=args.work_dir,
        dry_run_limit=args.dry_run_limit,
        fast_numpy_bls=args.fast_numpy_bls,
        max_workers=args.max_workers,
        skip_tap=args.skip_tap,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
