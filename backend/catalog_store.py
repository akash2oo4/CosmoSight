"""Read-only DuckDB packed Parquet catalog store & BLAS cosine retrieval engine.

Queries the 5 Zstd Parquet tables (``sky_showcase``, ``cutouts_showcase``,
``spectra_showcase``, ``gnn_edges``, ``lightcurves_showcase``) under a strict
``32 MB`` DuckDB memory limit, and serves sub-20ms cross-modal cosine similarity
retrieval via single BLAS ``sgemv`` over in-memory L2-normalized float32
``embeddings_img.npy`` and ``embeddings_spec.npy``.

Zero imports from ``dl/``, ``torch``, ``astropy``, ``pandas``, ``scipy``, or ``sklearn``.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import duckdb
import numpy as np

from backend.config import APIError, Settings
from backend.preprocessing import (
    assign_anomaly_reason_tag,
    compute_emission_lines,
    summarize_redshift_posterior,
)
from backend.schemas import ResearchBenchmarksResponse

_CUTOUT_CACHE_MAXSIZE = 128

_PARQUET_TABLES: dict[str, str] = {
    "sky_showcase": "sky_showcase.parquet",
    "cutouts_showcase": "cutouts_showcase.parquet",
    "spectra_showcase": "spectra_showcase.parquet",
    "gnn_edges": "gnn_edges.parquet",
    "lightcurves_showcase": "lightcurves_showcase.parquet",
}

_LC_LABEL_SLUGS: dict[str, int] = {
    "0": 0,
    "planet": 0,
    "confirmed_exoplanet": 0,
    "confirmed exoplanet": 0,
    "1": 1,
    "eb": 1,
    "eclipsing_binary": 1,
    "eclipsing binary": 1,
    "2": 2,
    "non_transit": 2,
    "non-transit": 2,
    "fp": 2,
    "false_positive": 2,
    "non-transit / astrophysical fp": 2,
}


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


class CatalogStore:
    """Thread-safe DuckDB cursor factory, BLAS retrieval index, and startup JSON caches."""

    def __init__(self, settings: Settings, preprocess_config: dict[str, Any]) -> None:
        self.settings = settings
        self.cfg = preprocess_config
        self.catalog_dir: Path = settings.catalog_dir
        self.benchmarks_dir: Path = settings.benchmarks_dir

        self._conn = duckdb.connect(database=":memory:", read_only=False)
        self._conn.execute(f"SET memory_limit='{int(settings.duckdb_mem_mb)}MB';")
        self._conn.execute("SET threads=2;")
        self._conn.execute("SET preserve_insertion_order=false;")
        # Serialize DuckDB queries against the shared memory pool (cutouts_showcase is a
        # single ~26 MB column row group, so concurrent scans exceed DuckDB's memory limit).
        self._db_lock = threading.Lock()
        # Separate lock keeps cutout cache hits off _db_lock; lock order is always _db_lock -> _cache_lock.
        self._cache_lock = threading.Lock()
        self._cutout_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()

        self.available_tables: dict[str, bool] = {}
        self.catalog_counts: dict[str, int] = {"galaxies": 0, "gnn_edges": 0, "lightcurves": 0}
        self.embeddings_img: np.ndarray | None = None
        self.embeddings_spec: np.ndarray | None = None
        self._row_meta: list[dict[str, Any]] = []
        self._obj_to_row: dict[str, int] = {}
        self._preview_wavelength_64: list[float] = self._build_preview_wavelength_grid()

        self._cached_sky_field_bytes: bytes | None = None
        self._cached_umap_bytes: bytes | None = None
        self._cached_benchmarks: dict[str, Any] | None = None
        self.manifest_ok: bool = True

        self._initialize()

    def _build_preview_wavelength_grid(self) -> list[float]:
        spec_cfg = self.cfg["spectrum"]
        lam_min = float(spec_cfg.get("lambda_min_a", 3800.0))
        lam_max = float(spec_cfg.get("lambda_max_a", 9200.0))
        n_prev = int(spec_cfg.get("preview_bins", 64))
        grid = np.geomspace(lam_min, lam_max, n_prev, dtype=np.float64)
        return [round(float(x), 2) for x in grid]

    @contextmanager
    def cursor(self) -> Iterator[duckdb.DuckDBPyConnection]:
        with self._db_lock:
            cur = self._conn.cursor()
            try:
                yield cur
            finally:
                cur.close()

    def close(self) -> None:
        with self._db_lock:
            self._conn.close()

    def _verify_manifest_if_enabled(self) -> None:
        if not self.settings.verify_manifest:
            return
        mpath = self.settings.artifacts_dir / "manifest.sha256.json"
        if not mpath.is_file():
            self.manifest_ok = False
            return
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        for rel, meta in manifest.get("files", {}).items():
            fpath = self.settings.artifacts_dir / rel
            if not fpath.is_file():
                self.manifest_ok = False
                return
            raw = fpath.read_bytes()
            if len(raw) != int(meta["bytes"]) or hashlib.sha256(raw).hexdigest() != str(meta["sha256"]):
                self.manifest_ok = False
                return
        self.manifest_ok = True

    def _initialize(self) -> None:
        self._verify_manifest_if_enabled()

        # Register DuckDB read-only Parquet views (zero table copy into RAM)
        for view_name, fname in _PARQUET_TABLES.items():
            fpath = self.catalog_dir / fname
            if fpath.is_file():
                escaped = str(fpath.resolve()).replace("'", "''")
                self._conn.execute(f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{escaped}');")
                self.available_tables[view_name] = True
            else:
                self.available_tables[view_name] = False

        if self.available_tables.get("sky_showcase"):
            with self.cursor() as cur:
                self.catalog_counts["galaxies"] = int(cur.execute("SELECT COUNT(*) FROM sky_showcase").fetchone()[0])
                rows = cur.execute(
                    """
                    SELECT row_idx, obj_id, z_true, morphology_id, morphology_label, anomaly_score
                    FROM sky_showcase
                    ORDER BY row_idx ASC
                    """
                ).fetchall()
            self._row_meta = [
                {
                    "row_idx": int(r[0]),
                    "obj_id": str(r[1]),
                    "z_true": float(r[2]),
                    "morphology_id": int(r[3]),
                    "morphology_label": str(r[4]),
                    "anomaly_score": float(r[5]),
                }
                for r in rows
            ]
            self._obj_to_row = {m["obj_id"]: i for i, m in enumerate(self._row_meta)}

            # Pre-serialize default unfiltered JSON caches for < 1 ms responses
            self._cached_sky_field_bytes = json.dumps(self._query_sky_field_dict()).encode("utf-8")
            self._cached_umap_bytes = json.dumps(self._query_umap_dict(limit=5000)).encode("utf-8")

        if self.available_tables.get("gnn_edges"):
            with self.cursor() as cur:
                self.catalog_counts["gnn_edges"] = int(cur.execute("SELECT COUNT(*) FROM gnn_edges").fetchone()[0])

        if self.available_tables.get("lightcurves_showcase"):
            with self.cursor() as cur:
                self.catalog_counts["lightcurves"] = int(
                    cur.execute("SELECT COUNT(*) FROM lightcurves_showcase").fetchone()[0]
                )

        # Load and L2-normalize float32 retrieval embedding matrices
        e_img_p = self.catalog_dir / "embeddings_img.npy"
        e_spec_p = self.catalog_dir / "embeddings_spec.npy"
        if e_img_p.is_file():
            arr = np.ascontiguousarray(np.load(e_img_p), dtype=np.float32)
            norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
            self.embeddings_img = np.ascontiguousarray(arr / norms, dtype=np.float32)
        if e_spec_p.is_file():
            arr = np.ascontiguousarray(np.load(e_spec_p), dtype=np.float32)
            norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
            self.embeddings_spec = np.ascontiguousarray(arr / norms, dtype=np.float32)

        # Load and validate dl_metrics.json once at startup
        metrics_p = self.benchmarks_dir / "dl_metrics.json"
        if metrics_p.is_file():
            raw_m = json.loads(metrics_p.read_text(encoding="utf-8"))
            validated = ResearchBenchmarksResponse.model_validate(raw_m)
            self._cached_benchmarks = validated.model_dump()

    def _require_table(self, table: str) -> None:
        if not self.available_tables.get(table, False):
            fname = _PARQUET_TABLES[table]
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message=f"Required catalog artifact 'catalog/{fname}' is unavailable.",
                detail={"missing_artifacts": [f"catalog/{fname}"]},
            )

    def _morphology_classes_list(self) -> list[dict[str, Any]]:
        return [
            {"id": i, "label": name}
            for i, name in enumerate(self.cfg["taxonomies"]["gz10_classes"])
        ]

    def _lc_classes_list(self) -> list[dict[str, Any]]:
        return [
            {"id": i, "label": name}
            for i, name in enumerate(self.cfg["taxonomies"]["lc_classes"])
        ]

    # -----------------------------------------------------------------------
    # Sky Explorer Queries (Endpoints 2, 3, 4)
    # -----------------------------------------------------------------------
    def _query_sky_field_dict(
        self,
        morphology: int | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        min_anomaly: float | None = None,
        limit: int = 5000,
    ) -> dict[str, Any]:
        self._require_table("sky_showcase")
        clauses: list[str] = []
        params: list[Any] = []
        if morphology is not None:
            clauses.append("morphology_id = ?")
            params.append(int(morphology))
        if z_min is not None:
            clauses.append("z_true >= ?")
            params.append(float(z_min))
        if z_max is not None:
            clauses.append("z_true <= ?")
            params.append(float(z_max))
        if min_anomaly is not None:
            clauses.append("anomaly_score >= ?")
            params.append(float(min_anomaly))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT obj_id, ra, dec, z_true, z_pred, morphology_id, morphology_label, anomaly_score, mag_r
            FROM sky_showcase
            {where_sql}
            ORDER BY row_idx ASC
            LIMIT ?
        """
        params.append(int(limit))

        with self.cursor() as cur:
            rows = cur.execute(sql, params).fetchall()

        objects = [
            {
                "obj_id": str(r[0]),
                "ra": round(float(r[1]), 6),
                "dec": round(float(r[2]), 6),
                "z_true": round(float(r[3]), 5),
                "z_pred": round(float(r[4]), 5),
                "morphology_id": int(r[5]),
                "morphology_label": str(r[6]),
                "anomaly_score": round(float(r[7]), 4),
                "mag_r": round(float(r[8]), 3) if _safe_float(r[8]) is not None else None,
            }
            for r in rows
        ]
        if objects:
            ras = [o["ra"] for o in objects]
            decs = [o["dec"] for o in objects]
            bounds = {
                "ra_min": min(ras),
                "ra_max": max(ras),
                "dec_min": min(decs),
                "dec_max": max(decs),
            }
        else:
            bounds = {"ra_min": 0.0, "ra_max": 0.0, "dec_min": 0.0, "dec_max": 0.0}

        return {
            "total": len(objects),
            "bounds": bounds,
            "morphology_classes": self._morphology_classes_list(),
            "objects": objects,
        }

    def get_sky_field(
        self,
        morphology: int | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        min_anomaly: float | None = None,
        limit: int = 5000,
    ) -> bytes | dict[str, Any]:
        """Return pre-serialized bytes for default unfiltered query, else parameterized DuckDB dict."""
        self._require_table("sky_showcase")
        if (
            morphology is None
            and z_min is None
            and z_max is None
            and min_anomaly is None
            and limit == 5000
            and self._cached_sky_field_bytes is not None
        ):
            return self._cached_sky_field_bytes
        return self._query_sky_field_dict(
            morphology=morphology,
            z_min=z_min,
            z_max=z_max,
            min_anomaly=min_anomaly,
            limit=limit,
        )

    def get_cutout_webp(self, obj_id: str, variant: str) -> bytes:
        """Read ``raw_webp`` or ``denoised_webp`` BLOB from bounded LRU cache or ``cutouts_showcase.parquet``."""
        self._require_table("cutouts_showcase")
        cache_key = (obj_id, variant)
        with self._cache_lock:
            cached = self._cutout_cache.get(cache_key)
            if cached is not None:
                self._cutout_cache.move_to_end(cache_key)
                return cached

        col = "raw_webp" if variant == "raw" else "denoised_webp"
        with self._db_lock:
            # Re-check cache after acquiring _db_lock to coalesce concurrent misses on the same cutout.
            with self._cache_lock:
                cached = self._cutout_cache.get(cache_key)
                if cached is not None:
                    self._cutout_cache.move_to_end(cache_key)
                    return cached

            cur = self._conn.cursor()
            try:
                row = cur.execute(
                    f"SELECT {col} FROM cutouts_showcase WHERE obj_id = ? LIMIT 1", [obj_id]
                ).fetchone()
            finally:
                cur.close()

            if row is None or row[0] is None:
                raise APIError(
                    status_code=404,
                    code="OBJECT_NOT_FOUND",
                    message=f"Cutout '{variant}' not found for galaxy '{obj_id}'.",
                    detail={"obj_id": obj_id, "variant": variant},
                )

            data = bytes(row[0])
            with self._cache_lock:
                self._cutout_cache[cache_key] = data
                self._cutout_cache.move_to_end(cache_key)
                while len(self._cutout_cache) > _CUTOUT_CACHE_MAXSIZE:
                    self._cutout_cache.popitem(last=False)
            return data

    def get_sky_object(self, obj_id: str, max_neighbors: int = 10) -> dict[str, Any]:
        """Assemble complete multimodal galaxy packet from packed Parquet tables."""
        self._require_table("sky_showcase")
        self._require_table("spectra_showcase")

        with self.cursor() as cur:
            sky_row = cur.execute(
                """
                SELECT
                    obj_id, ra, dec, healpix_id, z_true, z_pred, z_std,
                    z_aleatoric_std, z_epistemic_std, z_hdi90_low, z_hdi90_high,
                    z_is_bimodal, z_pdf_240, log_mstar, mag_r,
                    morphology_id, morphology_label, morphology_probs, morphology_epistemic_std,
                    anomaly_score, anomaly_vae_recon, anomaly_mahalanobis, anomaly_clip_disagree,
                    denoise_psnr_db, denoise_flux_err_pct,
                    gnn_env_prob, gnn_mlp_prob, is_quenched_spec, dn4000, ew_halpha_a
                FROM sky_showcase
                WHERE obj_id = ?
                LIMIT 1
                """,
                [obj_id],
            ).fetchone()
            if sky_row is None:
                raise APIError(
                    status_code=404,
                    code="OBJECT_NOT_FOUND",
                    message=f"Galaxy '{obj_id}' was not found in the showcase catalog.",
                    detail={"obj_id": obj_id},
                )

            spec_row = cur.execute(
                """
                SELECT
                    wavelength_angstrom, flux_f16, ivar_mask, spectral_attn_f16,
                    cam_grid, vit_attn_grid
                FROM spectra_showcase
                WHERE obj_id = ?
                LIMIT 1
                """,
                [obj_id],
            ).fetchone()

            edges_raw = []
            if self.available_tables.get("gnn_edges"):
                edges_raw = cur.execute(
                    """
                    SELECT src_obj_id, dst_obj_id, angular_sep_arcmin, comoving_dist_mpc, dv_kms, gatv2_attn_weight
                    FROM gnn_edges
                    WHERE src_obj_id = ? OR dst_obj_id = ?
                    ORDER BY gatv2_attn_weight DESC
                    LIMIT ?
                    """,
                    [obj_id, obj_id, int(max_neighbors)],
                ).fetchall()

            neighbor_ids = sorted(
                {str(e[0]) for e in edges_raw} | {str(e[1]) for e in edges_raw} | {obj_id}
            )
            placeholders = ", ".join(["?"] * len(neighbor_ids))
            node_rows = cur.execute(
                f"""
                SELECT obj_id, ra, dec, z_true, morphology_id, morphology_label, gnn_env_prob, is_quenched_spec
                FROM sky_showcase
                WHERE obj_id IN ({placeholders})
                """,
                neighbor_ids,
            ).fetchall()

        (
            oid, ra, dec, hpix, z_true, z_pred, _z_std,
            z_ale, z_epi, _hdi_lo, _hdi_hi,
            _z_bi, z_pdf_240, log_mstar, mag_r,
            morph_id, morph_label, morph_probs, morph_ep_std,
            anom_score, anom_rec, anom_mah, anom_clip,
            den_psnr, den_flux_err,
            gnn_prob, mlp_prob, is_quenched, dn4000, ew_ha,
        ) = sky_row

        # Unpack spectrum, CAM (16x16), and ViT rollout (8x8) from spectra_showcase
        if spec_row is not None:
            lam_arr = [round(float(x), 2) for x in spec_row[0]]
            flux_arr = np.frombuffer(bytes(spec_row[1]), dtype=np.float16).astype(np.float32)
            ivar_arr = [int(x) for x in spec_row[2]]
            sattn_arr = np.frombuffer(bytes(spec_row[3]), dtype=np.float16).astype(np.float32)
            cam_u8 = np.asarray(spec_row[4], dtype=np.float32).reshape(16, 16) / 255.0
            vit_u8 = np.asarray(spec_row[5], dtype=np.float32).reshape(8, 8) / 255.0
            cam_grid = [[round(float(v), 4) for v in row] for row in cam_u8]
            vit_grid = [[round(float(v), 4) for v in row] for row in vit_u8]
        else:
            lam_arr = []
            flux_arr = np.zeros(0, dtype=np.float32)
            ivar_arr = []
            sattn_arr = np.zeros(0, dtype=np.float32)
            cam_grid = [[0.0] * 16 for _ in range(16)]
            vit_grid = [[0.0] * 8 for _ in range(8)]

        # Reconstruct canonical 240-bin redshift grid from preprocess_config
        z_cfg = self.cfg["redshift_grid"]
        z_min_g = float(z_cfg.get("min", 0.0))
        z_max_g = float(z_cfg.get("max", 0.45))
        n_bins_g = int(z_cfg.get("bins", 240))
        dz_g = (z_max_g - z_min_g) / float(n_bins_g)
        z_grid = np.linspace(z_min_g + 0.5 * dz_g, z_max_g - 0.5 * dz_g, n_bins_g, dtype=np.float64)

        posterior = summarize_redshift_posterior(
            z_grid=z_grid,
            pdf_raw=np.asarray(z_pdf_240, dtype=np.float64),
            cfg=self.cfg,
            z_mean_override=float(z_pred),
            aleatoric_std=float(z_ale),
            epistemic_std=float(z_epi),
        )

        gz_classes = self.cfg["taxonomies"]["gz10_classes"]
        probs_list = sorted(
            [
                {"class_id": i, "label": gz_classes[i], "prob": round(float(morph_probs[i]), 5)}
                for i in range(min(len(gz_classes), len(morph_probs)))
            ],
            key=lambda item: item["prob"],
            reverse=True,
        )

        # Tangent-plane sky offsets in arcminutes for local Cosmic Web mini-graph
        c_ra = float(ra)
        c_dec = float(dec)
        cos_dec = math.cos(math.radians(c_dec))
        nodes = []
        for nr in node_rows:
            n_oid, n_ra, n_dec, n_z, n_mid, n_mlab, n_gprob, n_quench = nr
            d_ra = ((float(n_ra) - c_ra + 180.0) % 360.0 - 180.0) * cos_dec * 60.0
            d_dec = (float(n_dec) - c_dec) * 60.0
            nodes.append(
                {
                    "obj_id": str(n_oid),
                    "ra": round(float(n_ra), 6),
                    "dec": round(float(n_dec), 6),
                    "delta_ra_arcmin": round(d_ra, 3),
                    "delta_dec_arcmin": round(d_dec, 3),
                    "z_true": round(float(n_z), 5),
                    "morphology_id": int(n_mid),
                    "morphology_label": str(n_mlab),
                    "gnn_env_prob": round(float(n_gprob), 4),
                    "is_quenched_spec": bool(n_quench) if n_quench is not None else None,
                    "is_center": str(n_oid) == str(oid),
                }
            )
        nodes.sort(key=lambda n: (not n["is_center"], n["obj_id"]))

        edges = [
            {
                "src_obj_id": str(e[0]),
                "dst_obj_id": str(e[1]),
                "angular_sep_arcmin": round(float(e[2]), 3),
                "comoving_dist_mpc": round(float(e[3]), 3) if _safe_float(e[3]) is not None else None,
                "dv_kms": round(float(e[4]), 2) if _safe_float(e[4]) is not None else None,
                "gatv2_attn_weight": round(float(e[5]), 4),
            }
            for e in edges_raw
        ]

        return {
            "obj_id": str(oid),
            "ra": round(c_ra, 6),
            "dec": round(c_dec, 6),
            "healpix_id": int(hpix),
            "z_true": round(float(z_true), 5),
            "log_mstar": round(float(log_mstar), 3) if _safe_float(log_mstar) is not None else None,
            "mag_r": round(float(mag_r), 3) if _safe_float(mag_r) is not None else None,
            "cutouts": {
                "raw_url": f"/api/sky/cutout/{oid}/raw",
                "denoised_url": f"/api/sky/cutout/{oid}/denoised",
                "denoise_psnr_db": round(float(den_psnr), 2) if _safe_float(den_psnr) is not None else None,
                "denoise_flux_err_pct": round(float(den_flux_err), 3) if _safe_float(den_flux_err) is not None else None,
                "cam_grid": cam_grid,
                "cam_size": 16,
                "vit_attn_grid": vit_grid,
            },
            "morphology": {
                "predicted_id": int(morph_id),
                "predicted_label": str(morph_label),
                "probabilities": probs_list,
                "epistemic_std": round(float(morph_ep_std), 5),
            },
            "redshift_posterior": posterior,
            "spectrum": {
                "wavelength_angstrom": lam_arr,
                "flux": [round(float(x), 4) for x in flux_arr],
                "ivar_mask": ivar_arr,
                "spectral_attn": [round(float(x), 4) for x in sattn_arr],
                "emission_lines": compute_emission_lines(float(z_true), self.cfg),
            },
            "anomaly": {
                "score": round(float(anom_score), 4),
                "vae_recon_error": round(float(anom_rec), 4),
                "latent_mahalanobis": round(float(anom_mah), 4),
                "astroclip_disagreement": round(float(anom_clip), 4),
                "reason_tag": assign_anomaly_reason_tag(float(anom_rec), float(anom_mah), float(anom_clip)),
            },
            "cosmic_web": {
                "gnn_env_prob": round(float(gnn_prob), 4),
                "mlp_env_prob": round(float(mlp_prob), 4),
                "is_quenched_spec": bool(is_quenched) if is_quenched is not None else None,
                "dn4000": round(float(dn4000), 3) if _safe_float(dn4000) is not None else None,
                "ew_halpha_a": round(float(ew_ha), 3) if _safe_float(ew_ha) is not None else None,
                "nodes": nodes,
                "edges": edges,
            },
        }

    # -----------------------------------------------------------------------
    # Latent Universe, Cross-Modal Retrieval & Anomalies (Endpoints 6, 7, 8)
    # -----------------------------------------------------------------------
    def _query_umap_dict(self, limit: int = 5000) -> dict[str, Any]:
        self._require_table("sky_showcase")
        with self.cursor() as cur:
            rows = cur.execute(
                """
                SELECT obj_id, umap_x, umap_y, umap_z, z_true, morphology_id, morphology_label, anomaly_score
                FROM sky_showcase
                ORDER BY row_idx ASC
                LIMIT ?
                """,
                [int(limit)],
            ).fetchall()
        points = [
            {
                "obj_id": str(r[0]),
                "x": round(float(r[1]), 4),
                "y": round(float(r[2]), 4),
                "z": round(float(r[3]), 4),
                "z_true": round(float(r[4]), 5),
                "morphology_id": int(r[5]),
                "morphology_label": str(r[6]),
                "anomaly_score": round(float(r[7]), 4),
                "cutout_raw_url": f"/api/sky/cutout/{r[0]}/raw",
            }
            for r in rows
        ]
        return {
            "total": len(points),
            "morphology_classes": self._morphology_classes_list(),
            "points": points,
        }

    def get_universe_umap(self, limit: int = 5000) -> bytes | dict[str, Any]:
        self._require_table("sky_showcase")
        if limit == 5000 and self._cached_umap_bytes is not None:
            return self._cached_umap_bytes
        return self._query_umap_dict(limit=limit)

    @staticmethod
    def _top_k_cosine(
        query_vec: np.ndarray,
        target_matrix: np.ndarray,
        k: int,
        exclude_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        scores = target_matrix @ q
        if exclude_idx is not None:
            scores = scores.copy()
            scores[exclude_idx] = -np.inf
        avail = len(scores) - (1 if exclude_idx is not None else 0)
        k_eff = min(int(k), max(avail, 0))
        if k_eff <= 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        if k_eff == len(scores):
            order = np.argsort(-scores)
            return order, scores[order]
        top_part = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_sorted = top_part[np.argsort(-scores[top_part])]
        return top_sorted, scores[top_sorted]

    def search_nearest_spectra_by_embedding(self, emb_img: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
        """BLAS ``sgemv`` top-K nearest catalog spectra for a live uploaded galaxy embedding."""
        if self.embeddings_spec is None or not self._row_meta:
            return []
        idxs, sims = self._top_k_cosine(emb_img, self.embeddings_spec, k=k)
        out: list[dict[str, Any]] = []
        for rank, (row_i, sim) in enumerate(zip(idxs, sims, strict=True), start=1):
            m = self._row_meta[int(row_i)]
            out.append(
                {
                    "rank": rank,
                    "obj_id": m["obj_id"],
                    "cosine_similarity": round(float(sim), 5),
                    "z_true": round(float(m["z_true"]), 5),
                    "morphology_id": int(m["morphology_id"]),
                    "morphology_label": m["morphology_label"],
                    "cutout_raw_url": f"/api/sky/cutout/{m['obj_id']}/raw",
                }
            )
        return out

    def retrieve_by_obj_id(self, mode: str, obj_id: str, k: int = 8) -> dict[str, Any]:
        """Sub-20ms cross-modal or visual-twin retrieval over held-out showcase galaxies."""
        if self.embeddings_img is None or self.embeddings_spec is None or not self._row_meta:
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message="AstroCLIP embedding matrices are unavailable.",
                detail={"missing_artifacts": ["catalog/embeddings_img.npy", "catalog/embeddings_spec.npy"]},
            )
        if obj_id not in self._obj_to_row:
            raise APIError(
                status_code=404,
                code="OBJECT_NOT_FOUND",
                message=f"Galaxy '{obj_id}' was not found in the AstroCLIP retrieval catalog.",
                detail={"obj_id": obj_id},
            )

        t0 = time.perf_counter()
        q_idx = self._obj_to_row[obj_id]
        q_meta = self._row_meta[q_idx]

        if mode == "image-to-spectrum":
            idxs, sims = self._top_k_cosine(self.embeddings_img[q_idx], self.embeddings_spec, k=k, exclude_idx=None)
        elif mode == "spectrum-to-image":
            idxs, sims = self._top_k_cosine(self.embeddings_spec[q_idx], self.embeddings_img, k=k, exclude_idx=None)
        elif mode == "image-to-image":
            idxs, sims = self._top_k_cosine(self.embeddings_img[q_idx], self.embeddings_img, k=k, exclude_idx=q_idx)
        else:
            raise APIError(
                status_code=422,
                code="INVALID_RETRIEVAL_MODE",
                message=f"Unsupported retrieval mode '{mode}'.",
            )

        match_ids = [self._row_meta[int(i)]["obj_id"] for i in idxs]
        preview_map: dict[str, list[float]] = {}
        if match_ids and self.available_tables.get("spectra_showcase"):
            placeholders = ", ".join(["?"] * len(match_ids))
            with self.cursor() as cur:
                p_rows = cur.execute(
                    f"SELECT obj_id, spectrum_preview_flux FROM spectra_showcase WHERE obj_id IN ({placeholders})",
                    match_ids,
                ).fetchall()
            for p_oid, p_flux in p_rows:
                preview_map[str(p_oid)] = [round(float(v), 4) for v in p_flux]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        results = []
        for rank, (row_i, sim) in enumerate(zip(idxs, sims, strict=True), start=1):
            m = self._row_meta[int(row_i)]
            m_oid = m["obj_id"]
            p_flux = preview_map.get(m_oid, [0.0] * len(self._preview_wavelength_64))
            results.append(
                {
                    "rank": rank,
                    "obj_id": m_oid,
                    "cosine_similarity": round(float(sim), 5),
                    "is_exact_match": m_oid == obj_id,
                    "z_true": round(float(m["z_true"]), 5),
                    "morphology_id": int(m["morphology_id"]),
                    "morphology_label": m["morphology_label"],
                    "anomaly_score": round(float(m["anomaly_score"]), 4),
                    "cutout_raw_url": f"/api/sky/cutout/{m_oid}/raw",
                    "spectrum_preview": {
                        "wavelength_angstrom": self._preview_wavelength_64,
                        "flux": p_flux,
                    },
                }
            )

        return {
            "mode": mode,
            "query_obj_id": obj_id,
            "query_z_true": round(float(q_meta["z_true"]), 5),
            "query_morphology_label": q_meta["morphology_label"],
            "query_cutout_raw_url": f"/api/sky/cutout/{obj_id}/raw",
            "latency_ms": round(latency_ms, 2),
            "results": results,
        }

    def get_anomalies(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        """Top-K cosmic anomalies ordered strictly descending by combined standardized score."""
        self._require_table("sky_showcase")
        with self.cursor() as cur:
            rows = cur.execute(
                """
                SELECT
                    obj_id, ra, dec, z_true, morphology_id, morphology_label,
                    anomaly_score, anomaly_vae_recon, anomaly_mahalanobis, anomaly_clip_disagree
                FROM sky_showcase
                ORDER BY anomaly_score DESC, obj_id ASC
                LIMIT ? OFFSET ?
                """,
                [int(limit), int(offset)],
            ).fetchall()

        items = []
        for idx, r in enumerate(rows, start=offset + 1):
            oid, ra, dec, zt, mid, mlab, asc, s_rec, s_mah, s_clip = r
            items.append(
                {
                    "rank": idx,
                    "obj_id": str(oid),
                    "ra": round(float(ra), 6),
                    "dec": round(float(dec), 6),
                    "z_true": round(float(zt), 5),
                    "morphology_id": int(mid),
                    "morphology_label": str(mlab),
                    "anomaly_score": round(float(asc), 4),
                    "anomaly_vae_recon": round(float(s_rec), 4),
                    "anomaly_mahalanobis": round(float(s_mah), 4),
                    "anomaly_clip_disagree": round(float(s_clip), 4),
                    "reason_tag": assign_anomaly_reason_tag(float(s_rec), float(s_mah), float(s_clip)),
                    "cutout_raw_url": f"/api/sky/cutout/{oid}/raw",
                    "cutout_denoised_url": f"/api/sky/cutout/{oid}/denoised",
                }
            )

        return {
            "total_catalog": self.catalog_counts["galaxies"],
            "limit": int(limit),
            "offset": int(offset),
            "items": items,
        }

    # -----------------------------------------------------------------------
    # Exoplanet Transits Catalog Queries (Endpoints 9, 10)
    # -----------------------------------------------------------------------
    def list_transits(
        self,
        label: str | None = None,
        mission: str | None = None,
        search: str | None = None,
        limit: int = 300,
    ) -> dict[str, Any]:
        self._require_table("lightcurves_showcase")
        lc_classes = self.cfg["taxonomies"]["lc_classes"]
        clauses: list[str] = []
        params: list[Any] = []

        if label is not None and label.strip():
            key = label.strip().lower()
            if key not in _LC_LABEL_SLUGS:
                raise APIError(
                    status_code=422,
                    code="INVALID_LABEL_FILTER",
                    message=f"Unsupported transit label filter '{label}'. Use 0/1/2 or planet/eb/non_transit.",
                )
            clauses.append("true_label = ?")
            params.append(lc_classes[_LC_LABEL_SLUGS[key]])

        if mission is not None and mission.strip():
            clauses.append("LOWER(mission) = LOWER(?)")
            params.append(mission.strip())

        if search is not None and search.strip():
            clauses.append("LOWER(star_id) LIKE LOWER(?)")
            params.append(f"%{search.strip()}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT star_id, mission, true_label, period_days, duration_hours, transit_depth_ppm, bls_snr, pred_patchtst_probs
            FROM lightcurves_showcase
            {where_sql}
            ORDER BY star_id ASC
            LIMIT ?
        """
        params.append(int(limit))

        with self.cursor() as cur:
            rows = cur.execute(sql, params).fetchall()

        targets = [
            {
                "star_id": str(r[0]),
                "mission": str(r[1]),
                "true_label": str(r[2]),
                "period_days": round(float(r[3]), 5),
                "duration_hours": round(float(r[4]), 3),
                "transit_depth_ppm": round(float(r[5]), 1),
                "bls_snr": round(float(r[6]), 2) if _safe_float(r[6]) is not None else None,
                "patchtst_planet_prob": round(float(r[7][0]), 5),
            }
            for r in rows
        ]
        return {
            "total": len(targets),
            "classes": self._lc_classes_list(),
            "targets": targets,
        }

    def get_transit_detail(self, star_id: str) -> dict[str, Any]:
        self._require_table("lightcurves_showcase")
        lc_classes = self.cfg["taxonomies"]["lc_classes"]
        with self.cursor() as cur:
            row = cur.execute(
                """
                SELECT
                    star_id, mission, true_label, period_days, epoch_t0_btjd,
                    duration_hours, transit_depth_ppm, bls_snr, radius_ratio, stellar_teff_k,
                    global_time, global_flux, global_valid_mask, global_attn,
                    local_phase, local_flux, local_attn,
                    pred_patchtst_probs, pred_patchtst_std,
                    pred_resnet1d_probs, pred_resnet1d_std,
                    pred_lgbm_probs
                FROM lightcurves_showcase
                WHERE star_id = ?
                LIMIT 1
                """,
                [star_id],
            ).fetchone()

        if row is None:
            raise APIError(
                status_code=404,
                code="STAR_NOT_FOUND",
                message=f"Target '{star_id}' was not found in the exoplanet transit showcase.",
                detail={"star_id": star_id},
            )

        (
            sid, mission, true_lbl, p_days, t0_btjd,
            dur_h, depth_ppm, bls_snr, r_ratio, teff,
            g_time, g_flux, g_mask, g_attn,
            l_phase, l_flux, l_attn,
            p_ptst, std_ptst,
            p_r1d, std_r1d,
            p_lgbm,
        ) = row

        def _mk_verdict(name: str, probs_seq: Any, ep_std: float | None) -> dict[str, Any]:
            probs_arr = [float(x) for x in probs_seq]
            pred_i = int(np.argmax(probs_arr))
            return {
                "model": name,
                "predicted_label": lc_classes[pred_i],
                "probabilities": [
                    {"class_id": i, "label": lc_classes[i], "prob": round(probs_arr[i], 5)}
                    for i in range(len(lc_classes))
                ],
                "epistemic_std": round(float(ep_std), 5) if ep_std is not None else None,
                "latency_ms": None,
            }

        verdicts = [
            _mk_verdict("PatchTST Transformer", p_ptst, float(std_ptst)),
            _mk_verdict("Dual-View 1D-ResNet", p_r1d, float(std_r1d)),
            _mk_verdict("BLS + LightGBM Baseline", p_lgbm, None),
        ]

        return {
            "star_id": str(sid),
            "mission": str(mission),
            "true_label": str(true_lbl),
            "period_days": round(float(p_days), 5),
            "epoch_t0_btjd": round(float(t0_btjd), 5),
            "duration_hours": round(float(dur_h), 3),
            "transit_depth_ppm": round(float(depth_ppm), 1),
            "bls_snr": round(float(bls_snr), 2) if _safe_float(bls_snr) is not None else None,
            "radius_ratio": round(float(r_ratio), 5) if _safe_float(r_ratio) is not None else None,
            "stellar_teff_k": round(float(teff), 1) if _safe_float(teff) is not None else None,
            "global_view": {
                "time": [round(float(x), 5) for x in g_time],
                "flux": [round(float(x), 5) for x in g_flux],
                "valid_mask": [int(x) for x in g_mask],
                "attention": [round(float(x), 4) for x in g_attn],
            },
            "local_view": {
                "phase": [round(float(x), 5) for x in l_phase],
                "flux": [round(float(x), 5) for x in l_flux],
                "attention": [round(float(x), 4) for x in l_attn],
            },
            "verdicts": verdicts,
        }

    # -----------------------------------------------------------------------
    # Research Lab Benchmarks (Endpoint 12)
    # -----------------------------------------------------------------------
    def get_research_benchmarks(self) -> dict[str, Any]:
        if self._cached_benchmarks is None:
            raise APIError(
                status_code=503,
                code="ARTIFACTS_UNAVAILABLE",
                message="Research metrics file 'benchmarks/dl_metrics.json' is unavailable.",
                detail={"missing_artifacts": ["benchmarks/dl_metrics.json"]},
            )
        return self._cached_benchmarks
