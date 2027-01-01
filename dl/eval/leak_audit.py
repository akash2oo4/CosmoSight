"""Automated spatial, cross-catalog, star-ID, and Cosmic Web leakage auditor.

Writes ``data_artifacts/benchmarks/phase1_data_audit.json`` and raises ``RuntimeError``
on any sky-tile overlap, guard-band breach, cross-catalog leak, shared ``tic_id``, or
cross-split Cosmic Web graph edge.

CLI usage (headless colab-mcp or local):
    python -m dl.eval.leak_audit --work-dir /content/cosmosight_work
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dl import config
from dl.data.splits import compute_min_split_vertex_separation_deg, radec_to_healpix


def audit_sky_splits(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    splits: np.ndarray,
    min_vertex_sep_deg: float = config.MIN_SPLIT_SEPARATION_DEG,
) -> dict[str, Any]:
    """Verify zero Order-4 HEALPix overlap and strict polygon-vertex separation."""
    pix = radec_to_healpix(ra_deg, dec_deg, nside=config.HEALPIX_NSIDE, nested=True)
    sp = np.asarray(splits, dtype=str)

    tile_sets = {
        s: sorted({int(p) for p in pix[sp == s]})
        for s in ("train", "val", "test")
    }
    guard_set = set(config.ALL_GUARD_HEALPIX_TILES)
    active_guard_hits = sorted(
        (set(tile_sets["train"]) | set(tile_sets["val"]) | set(tile_sets["test"])) & guard_set
    )

    overlaps = {
        "train_val": sorted(set(tile_sets["train"]) & set(tile_sets["val"])),
        "train_test": sorted(set(tile_sets["train"]) & set(tile_sets["test"])),
        "val_test": sorted(set(tile_sets["val"]) & set(tile_sets["test"])),
    }
    total_overlap = sum(len(v) for v in overlaps.values()) + len(active_guard_hits)

    sep_tv = compute_min_split_vertex_separation_deg(tile_sets["train"], tile_sets["val"])
    sep_vt = compute_min_split_vertex_separation_deg(tile_sets["val"], tile_sets["test"])
    sep_tt = compute_min_split_vertex_separation_deg(tile_sets["train"], tile_sets["test"])
    min_gap = min(sep_tv, sep_vt, sep_tt)

    passed = total_overlap == 0 and min_gap >= min_vertex_sep_deg
    return {
        "passed": bool(passed),
        "healpix_order": config.HEALPIX_ORDER,
        "healpix_nside": config.HEALPIX_NSIDE,
        "tile_counts": {k: len(v) for k, v in tile_sets.items()},
        "row_counts": {k: int(np.sum(sp == k)) for k in ("train", "val", "test")},
        "overlap_tiles": overlaps,
        "guard_band_leaks": active_guard_hits,
        "sky_leakage_overlap_count": int(total_overlap),
        "vertex_separation_deg": {
            "train_val": round(sep_tv, 4),
            "val_test": round(sep_vt, 4),
            "train_test": round(sep_tt, 4),
            "min_adjacent": round(min_gap, 4),
            "required_min": min_vertex_sep_deg,
        },
    }


def audit_cross_catalog_sky_overlap(
    gz10_ra: np.ndarray,
    gz10_dec: np.ndarray,
    gz10_splits: np.ndarray,
) -> dict[str, Any]:
    """Verify GZ10 Val/Test never touch MMU Train tiles or Guard Bands, and GZ10 Train
    never touches MMU Val/Test tiles.
    """
    hp4 = radec_to_healpix(gz10_ra, gz10_dec, nside=config.HEALPIX_NSIDE, nested=True)
    hp3 = radec_to_healpix(gz10_ra, gz10_dec, nside=config.GZ10_OUTSIDE_HEALPIX_NSIDE, nested=True)
    sp = np.asarray(gz10_splits, dtype=str)

    mmu_train = set(config.TRAIN_HEALPIX_TILES)
    mmu_val = set(config.VAL_HEALPIX_TILES)
    mmu_test = set(config.TEST_HEALPIX_TILES)
    mmu_guard = set(config.ALL_GUARD_HEALPIX_TILES)
    mmu_all = mmu_train | mmu_val | mmu_test | mmu_guard

    gz_train_hp4 = set(int(p) for p in hp4[sp == "train"])
    gz_val_hp4 = set(int(p) for p in hp4[sp == "val"])
    gz_test_hp4 = set(int(p) for p in hp4[sp == "test"])

    train_in_val_or_test = sorted(gz_train_hp4 & (mmu_val | mmu_test | mmu_guard))
    val_in_train_or_test = sorted(gz_val_hp4 & (mmu_train | mmu_test | mmu_guard))
    test_in_train_or_val = sorted(gz_test_hp4 & (mmu_train | mmu_val | mmu_guard))

    # Outside MMU tiles, verify Order-3 tile disjointness across GZ10 splits
    outside = np.array([int(p) not in mmu_all for p in hp4], dtype=bool)
    out_train = set(int(p) for p in hp3[outside & (sp == "train")])
    out_val = set(int(p) for p in hp3[outside & (sp == "val")])
    out_test = set(int(p) for p in hp3[outside & (sp == "test")])
    outside_hp3_overlaps = len(out_train & out_val) + len(out_train & out_test) + len(out_val & out_test)

    total_leaks = (
        len(train_in_val_or_test)
        + len(val_in_train_or_test)
        + len(test_in_train_or_val)
        + outside_hp3_overlaps
    )
    return {
        "passed": total_leaks == 0,
        "row_counts": {k: int(np.sum(sp == k)) for k in ("train", "val", "test", "dropped")},
        "gz10_train_leaks_into_mmu_val_test_guard": train_in_val_or_test,
        "gz10_val_leaks_into_mmu_train_test_guard": val_in_train_or_test,
        "gz10_test_leaks_into_mmu_train_val_guard": test_in_train_or_val,
        "outside_order3_tile_overlaps": int(outside_hp3_overlaps),
        "cross_catalog_leak_count": int(total_leaks),
    }


def audit_star_id_splits(star_ids: np.ndarray, splits: np.ndarray) -> dict[str, Any]:
    """Verify zero shared star IDs (``tic_id`` / ``kepid``) across Train/Val/Test."""
    sids = np.asarray(star_ids)
    sp = np.asarray(splits, dtype=str)
    sets = {k: set(sids[sp == k].tolist()) for k in ("train", "val", "test")}
    tv = len(sets["train"] & sets["val"])
    tt = len(sets["train"] & sets["test"])
    vt = len(sets["val"] & sets["test"])
    total = tv + tt + vt
    return {
        "passed": total == 0,
        "row_counts": {k: int(np.sum(sp == k)) for k in ("train", "val", "test")},
        "unique_stars": {k: len(v) for k, v in sets.items()},
        "overlap_counts": {"train_val": tv, "train_test": tt, "val_test": vt},
        "star_leakage_overlap_count": int(total),
    }


def audit_cosmic_web_graphs(
    edges_by_split: dict[str, dict[str, np.ndarray]],
    node_counts_by_split: dict[str, int],
    min_test_mean_degree: float = 1.5,
) -> dict[str, Any]:
    """Verify Cosmic Web edges stay strictly within bounds and have valid degree."""
    stats: dict[str, Any] = {}
    all_ok = True
    for sp in ("train", "val", "test"):
        n_nodes = int(node_counts_by_split.get(sp, 0))
        edata = edges_by_split.get(sp, {})
        ei = np.asarray(edata.get("edge_index", np.zeros((2, 0), dtype=np.int64)))
        ea = np.asarray(edata.get("edge_attr", np.zeros((0, 4), dtype=np.float32)))
        n_edges = int(ei.shape[1]) if ei.ndim == 2 else 0
        valid_bounds = True
        no_self_loops = True
        finite_attr = True
        if n_edges > 0:
            valid_bounds = bool((ei.min() >= 0) and (ei.max() < n_nodes))
            no_self_loops = bool(np.all(ei[0] != ei[1]))
            finite_attr = bool(ea.shape == (n_edges, 4) and np.all(np.isfinite(ea)))
        mean_deg = float(n_edges / max(n_nodes, 1))
        ok = valid_bounds and no_self_loops and finite_attr
        if sp == "test" and n_nodes >= 100 and mean_deg < min_test_mean_degree:
            ok = False
        all_ok = all_ok and ok
        stats[sp] = {
            "nodes": n_nodes,
            "directed_edges": n_edges,
            "mean_degree": round(mean_deg, 3),
            "valid_bounds": valid_bounds,
            "no_self_loops": no_self_loops,
            "finite_edge_attr": finite_attr,
            "passed": ok,
        }
    return {"passed": bool(all_ok), "splits": stats}


def generate_data_audit_report(
    work_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Run all Phase 1 audits over curated Parquet/NPZ files and write audit JSON."""
    dirs = config.get_work_subdirs(work_dir)
    curated = dirs["curated"]
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "work_dir": str(dirs["root"]),
        "checks": {},
        "provenance": {},
    }

    all_passed = True

    # 1. MMU Galaxies + Spectra + Cosmic Web Graphs
    mmu_cat_path = curated / "mmu" / "mmu_catalog.parquet"
    if mmu_cat_path.exists():
        df_mmu = pd.read_parquet(mmu_cat_path)
        sky_res = audit_sky_splits(
            df_mmu["ra"].to_numpy(), df_mmu["dec"].to_numpy(), df_mmu["split"].to_numpy()
        )
        report["checks"]["mmu_sky_splits"] = sky_res
        report["checks"]["mmu_redshift_summary"] = {
            "z_min": float(df_mmu["z"].min()),
            "z_max": float(df_mmu["z"].max()),
            "z_median": float(df_mmu["z"].median()),
            "quench_valid_fraction": float(df_mmu["quench_valid"].mean()) if "quench_valid" in df_mmu else 0.0,
            "quenched_rate_valid": float(
                df_mmu.loc[df_mmu["quench_valid"], "is_quenched_spec"].mean()
            )
            if "quench_valid" in df_mmu and df_mmu["quench_valid"].any()
            else 0.0,
            "provabgs_mstar_coverage": float(df_mmu["log_mstar"].notna().mean()) if "log_mstar" in df_mmu else 0.0,
        }
        all_passed = all_passed and sky_res["passed"]

        # Load per-split Cosmic Web graphs if present
        edges_by_split: dict[str, dict[str, np.ndarray]] = {}
        node_counts = {sp: int((df_mmu["split"] == sp).sum()) for sp in ("train", "val", "test")}
        graph_dir = curated / "mmu" / "cosmic_web_graphs"
        if graph_dir.exists():
            for sp in ("train", "val", "test"):
                p = graph_dir / f"{sp}_edges.npz"
                if p.exists():
                    with np.load(p) as npz:
                        edges_by_split[sp] = {"edge_index": npz["edge_index"], "edge_attr": npz["edge_attr"]}
            gnn_res = audit_cosmic_web_graphs(edges_by_split, node_counts)
            report["checks"]["cosmic_web_graphs"] = gnn_res
            all_passed = all_passed and gnn_res["passed"]

        prov_path = curated / "mmu" / "provenance.json"
        if prov_path.exists():
            report["provenance"]["mmu"] = json.loads(prov_path.read_text(encoding="utf-8"))

    # 2. Galaxy10 DECaLS Cross-Catalog Check
    gz_cat_path = curated / "gz10" / "gz10_catalog.parquet"
    if gz_cat_path.exists():
        df_gz = pd.read_parquet(gz_cat_path)
        gz_res = audit_cross_catalog_sky_overlap(
            df_gz["ra"].to_numpy(), df_gz["dec"].to_numpy(), df_gz["split"].to_numpy()
        )
        gz_res["class_balance"] = {
            int(k): int(v) for k, v in df_gz.loc[df_gz["split"] != "dropped", "label"].value_counts().sort_index().items()
        }
        report["checks"]["gz10_cross_catalog_splits"] = gz_res
        all_passed = all_passed and gz_res["passed"]
        prov_path = curated / "gz10" / "provenance.json"
        if prov_path.exists():
            report["provenance"]["gz10"] = json.loads(prov_path.read_text(encoding="utf-8"))

    # 3. Exoplanet Light Curves Star-ID Check
    tess_cat_path = curated / "tess" / "tess_catalog.parquet"
    if tess_cat_path.exists():
        df_tess = pd.read_parquet(tess_cat_path)
        star_res = audit_star_id_splits(
            df_tess["star_id"].to_numpy(), df_tess["split"].to_numpy()
        )
        star_res["class_balance"] = {
            int(k): int(v) for k, v in df_tess["label"].value_counts().sort_index().items()
        }
        report["checks"]["tess_star_id_splits"] = star_res
        all_passed = all_passed and star_res["passed"]
        prov_path = curated / "tess" / "provenance.json"
        if prov_path.exists():
            report["provenance"]["tess"] = json.loads(prov_path.read_text(encoding="utf-8"))

    if not report["checks"]:
        all_passed = False
        report["error"] = f"No curated catalogs found under {curated}"

    report["all_checks_passed"] = bool(all_passed)

    dest = Path(output_path) if output_path is not None else (config.BENCHMARKS_DIR / "phase1_data_audit.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Also mirror into work_dir/benchmarks for headless colab-mcp runs
    work_dest = dirs["benchmarks"] / "phase1_data_audit.json"
    work_dest.parent.mkdir(parents=True, exist_ok=True)
    if work_dest.resolve() != dest.resolve():
        work_dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if strict and not all_passed:
        raise RuntimeError(f"Phase 1 leakage audit FAILED. Inspect {dest}")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 anti-leakage & data quality audit.")
    parser.add_argument("--work-dir", type=str, default=None, help="Override COSMOSIGHT_WORK_DIR.")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path.")
    parser.add_argument("--no-strict", action="store_true", help="Do not exit non-zero on failure.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = generate_data_audit_report(
        work_dir=args.work_dir,
        output_path=args.output,
        strict=not args.no_strict,
    )
    print(json.dumps({"all_checks_passed": report["all_checks_passed"], "checks": list(report["checks"].keys())}, indent=2))


if __name__ == "__main__":
    main()
