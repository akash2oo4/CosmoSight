"""Anti-leakage sky/star partitioning, Planck 2018 cosmology, and 3D Cosmic Web graphs.

Enforces:
1. Contiguous Order-4 HEALPix sky splits (Train: 14, Val: 3, Test: 3) separated by
   two 4-tile excluded guard bands with verified spherical polygon-vertex gap >= 3.68 deg.
2. Zero cross-catalog leakage for Galaxy10 DECaLS: galaxies inside MMU Train/Val/Test
   tiles are forced into matching splits, Guard Band galaxies are dropped, and remaining
   galaxies are partitioned by Order-3 (nside=8) tiles via stratified greedy bin-packing.
3. Strict Star-ID (``tic_id`` / ``kepid``) group splits for exoplanet light curves.
4. Planck 2018 flat LambdaCDM comoving distances, Pillar 7 scalar node feature formulas,
   per-split 3D comoving cylindrical Cosmic Web graphs, and interior-core boundary masks.
"""

from __future__ import annotations

from typing import Any

import astropy.units as u
import numpy as np
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree

from dl import config


# ---------------------------------------------------------------------------
# 1. HEALPix Sky Partitioning & Exact Spherical Vertex Separation
# ---------------------------------------------------------------------------
def radec_to_healpix(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    nside: int = config.HEALPIX_NSIDE,
    nested: bool = config.HEALPIX_NESTED,
) -> np.ndarray:
    """Map celestial ``(RA, Dec)`` arrays in degrees to HEALPix pixel indices."""
    hp = HEALPix(nside=nside, order="nested" if nested else "ring")
    ra = np.asarray(ra_deg, dtype=np.float64) * u.deg
    dec = np.asarray(dec_deg, dtype=np.float64) * u.deg
    return np.asarray(hp.lonlat_to_healpix(ra, dec), dtype=np.int64)


def assign_mmu_sky_split(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign each galaxy ``(RA, Dec)`` to ``train|val|test|guard|outside``.

    Returns:
        ``(splits: ndarray[str], healpix_order4: ndarray[int64])``
    """
    pix = radec_to_healpix(ra_deg, dec_deg, nside=config.HEALPIX_NSIDE, nested=True)
    train_set = set(config.TRAIN_HEALPIX_TILES)
    val_set = set(config.VAL_HEALPIX_TILES)
    test_set = set(config.TEST_HEALPIX_TILES)
    guard_set = set(config.ALL_GUARD_HEALPIX_TILES)

    splits = np.full(pix.shape, "outside", dtype=object)
    for idx, p in enumerate(pix):
        pi = int(p)
        if pi in train_set:
            splits[idx] = "train"
        elif pi in val_set:
            splits[idx] = "val"
        elif pi in test_set:
            splits[idx] = "test"
        elif pi in guard_set:
            splits[idx] = "guard"
    return splits.astype(str), pix


def _tile_boundary_xyz(tile_ids: tuple[int, ...] | list[int], nside: int = config.HEALPIX_NSIDE, step: int = 8) -> np.ndarray:
    """Sample unit-sphere boundary vertices along every edge of the given HEALPix tiles."""
    hp = HEALPix(nside=nside, order="nested")
    pts = []
    for tid in tile_ids:
        lon, lat = hp.boundaries_lonlat([int(tid)], step=step)
        lon_r = lon.to_value(u.rad).ravel()
        lat_r = lat.to_value(u.rad).ravel()
        pts.append(
            np.stack(
                [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
                axis=1,
            )
        )
    return np.vstack(pts)


def compute_min_split_vertex_separation_deg(
    tiles_a: tuple[int, ...] | list[int],
    tiles_b: tuple[int, ...] | list[int],
    nside: int = config.HEALPIX_NSIDE,
) -> float:
    """Compute exact minimum spherical polygon-vertex distance (deg) between two tile sets."""
    if not tiles_a or not tiles_b:
        return float("inf")
    xyz_a = _tile_boundary_xyz(tiles_a, nside=nside, step=8)
    xyz_b = _tile_boundary_xyz(tiles_b, nside=nside, step=8)
    max_dot = float(np.clip(xyz_a @ xyz_b.T, -1.0, 1.0).max())
    return float(np.degrees(np.arccos(max_dot)))


def assign_gz10_sky_splits(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    labels: np.ndarray,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = config.SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition Galaxy10 DECaLS across disjoint sky tiles with strict MMU protection.

    Hard cross-catalog overrides:
    - Order-4 tiles in ``TRAIN_HEALPIX_TILES`` -> forced to ``"train"`` (prevents MAE/AstroCLIP
      unlabeled DESI cutouts from leaking into GZ10 Val/Test).
    - Order-4 tiles in ``VAL_HEALPIX_TILES`` -> forced to ``"val"``.
    - Order-4 tiles in ``TEST_HEALPIX_TILES`` -> forced to ``"test"``.
    - Order-4 tiles in ``GUARD_BAND_*`` -> assigned ``"dropped"`` (excluded from all splits).
    - Remaining galaxies outside the 28 MMU tiles are grouped by Order-3 (``nside=8``)
      HEALPix tiles via deterministic stratified greedy bin-packing to hit 70/15/15.

    Returns:
        ``(splits: ndarray[str], hp_order4: ndarray[int64], hp_order3: ndarray[int64])``
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = ra.size

    hp4 = radec_to_healpix(ra, dec, nside=config.HEALPIX_NSIDE, nested=True)
    hp3 = radec_to_healpix(ra, dec, nside=config.GZ10_OUTSIDE_HEALPIX_NSIDE, nested=True)

    train_set = set(config.TRAIN_HEALPIX_TILES)
    val_set = set(config.VAL_HEALPIX_TILES)
    test_set = set(config.TEST_HEALPIX_TILES)
    guard_set = set(config.ALL_GUARD_HEALPIX_TILES)

    splits = np.full(n, "", dtype=object)
    for i, p4 in enumerate(hp4):
        pi = int(p4)
        if pi in train_set:
            splits[i] = "train"
        elif pi in val_set:
            splits[i] = "val"
        elif pi in test_set:
            splits[i] = "test"
        elif pi in guard_set:
            splits[i] = "dropped"

    # Identify kept rows and target counts per class/split
    n_classes = int(max(len(config.GZ10_CLASS_NAMES), int(y.max()) + 1)) if n > 0 else 10
    kept_mask = splits != "dropped"
    split_names = ("train", "val", "test")
    target_counts = np.zeros((3, n_classes), dtype=np.float64)
    for c in range(n_classes):
        total_c = float(np.sum((y == c) & kept_mask))
        for s_idx, r in enumerate(ratios):
            target_counts[s_idx, c] = total_c * r

    current_counts = np.zeros((3, n_classes), dtype=np.float64)
    for s_idx, s_name in enumerate(split_names):
        m = splits == s_name
        if np.any(m):
            current_counts[s_idx] = np.bincount(y[m], minlength=n_classes)

    # Group unassigned galaxies by Order-3 HEALPix tile (largest tiles placed first)
    unassigned_idx = np.flatnonzero(splits == "")
    if unassigned_idx.size > 0:
        rng = np.random.default_rng(seed)
        tile_to_indices: dict[int, list[int]] = {}
        for i in unassigned_idx:
            tile_to_indices.setdefault(int(hp3[i]), []).append(int(i))

        # Deterministic tie-breaking via seeded shuffle, then sort descending by tile size
        tile_items = list(tile_to_indices.items())
        rng.shuffle(tile_items)
        tile_items.sort(key=lambda kv: len(kv[1]), reverse=True)

        for _, idxs in tile_items:
            tile_hist = np.bincount(y[idxs], minlength=n_classes).astype(np.float64)
            best_split = 0
            best_score = float("inf")
            for s_idx in range(3):
                # Minimize normalized squared deviation from class-stratified split targets
                cand = current_counts[s_idx] + tile_hist
                denom = np.maximum(target_counts[s_idx], 1.0)
                deficit_before = ((current_counts[s_idx] - target_counts[s_idx]) ** 2 / denom).sum()
                deficit_after = ((cand - target_counts[s_idx]) ** 2 / denom).sum()
                delta = deficit_after - deficit_before
                if delta < best_score:
                    best_score = delta
                    best_split = s_idx
            splits[idxs] = split_names[best_split]
            current_counts[best_split] += tile_hist

    return splits.astype(str), hp4, hp3


# ---------------------------------------------------------------------------
# 2. Star-ID Stratified Group Splits (Exoplanet Light Curves)
# ---------------------------------------------------------------------------
def assign_star_id_splits(
    star_ids: np.ndarray,
    labels: np.ndarray,
    ratios: tuple[float, float, float] = config.LC_SPLIT_RATIOS,
    seed: int = config.SEED,
) -> np.ndarray:
    """Split light curves strictly by ``star_id`` with deterministic class stratification.

    Guarantees zero shared stars across ``train``, ``val``, and ``test``.
    """
    sids = np.asarray(star_ids)
    y = np.asarray(labels, dtype=np.int64)
    if sids.size != y.size:
        raise ValueError("star_ids and labels must have equal length")

    n_classes = int(max(len(config.LC_CLASS_NAMES), int(y.max()) + 1)) if y.size > 0 else 3
    split_names = ("train", "val", "test")

    # Group row indices by unique star_id
    star_to_rows: dict[Any, list[int]] = {}
    for idx, sid in enumerate(sids):
        star_to_rows.setdefault(sid, []).append(idx)

    target_counts = np.zeros((3, n_classes), dtype=np.float64)
    for c in range(n_classes):
        total_c = float(np.sum(y == c))
        for s_idx, r in enumerate(ratios):
            target_counts[s_idx, c] = total_c * r

    current_counts = np.zeros((3, n_classes), dtype=np.float64)
    rng = np.random.default_rng(seed)
    items = list(star_to_rows.items())
    rng.shuffle(items)
    # Place multi-sector stars and rare planet stars first for balanced splits
    items.sort(key=lambda kv: (0 if 0 in y[kv[1]] else 1, -len(kv[1])))

    splits = np.empty(sids.size, dtype=object)
    for _, rows in items:
        hist = np.bincount(y[rows], minlength=n_classes).astype(np.float64)
        best_s = 0
        best_delta = float("inf")
        for s_idx in range(3):
            denom = np.maximum(target_counts[s_idx], 1.0)
            before = ((current_counts[s_idx] - target_counts[s_idx]) ** 2 / denom).sum()
            after = ((current_counts[s_idx] + hist - target_counts[s_idx]) ** 2 / denom).sum()
            delta = after - before
            if delta < best_delta:
                best_delta = delta
                best_s = s_idx
        splits[rows] = split_names[best_s]
        current_counts[best_s] += hist

    return splits.astype(str)


# ---------------------------------------------------------------------------
# 3. Planck 2018 Flat LambdaCDM Cosmology & Pillar 7 Scalar Node Features
# ---------------------------------------------------------------------------
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def comoving_distance_mpc(
    z: np.ndarray | float,
    h0: float = config.COSMO_H0_KMS_MPC,
    omega_m: float = config.COSMO_OMEGA_M,
    omega_l: float = config.COSMO_OMEGA_LAMBDA,
) -> np.ndarray:
    """Flat LambdaCDM line-of-sight comoving distance ``D_M(z)`` in Mpc (64-pt Gauss-Legendre)."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    z_clamped = np.maximum(z_arr, 0.0)
    # Map [-1, 1] -> [0, z_i]
    half_z = 0.5 * z_clamped[:, None]
    zp = half_z * (_GL_NODES[None, :] + 1.0)
    ez = np.sqrt(omega_m * (1.0 + zp) ** 3 + omega_l)
    integral = (half_z * (_GL_WEIGHTS[None, :] / ez)).sum(axis=1)
    d_h = config.SPEED_OF_LIGHT_KMS / h0
    return (d_h * integral).astype(np.float64)


def luminosity_distance_mpc(z: np.ndarray | float) -> np.ndarray:
    """Luminosity distance ``D_L(z) = (1 + z) * D_M(z)`` in Mpc."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    return (1.0 + z_arr) * comoving_distance_mpc(z_arr)


def angular_diameter_distance_mpc(z: np.ndarray | float) -> np.ndarray:
    """Angular diameter distance ``D_A(z) = D_M(z) / (1 + z)`` in Mpc."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    return comoving_distance_mpc(z_arr) / (1.0 + z_arr)


def compute_gnn_scalar_features(
    flux_r: np.ndarray,
    ebv: np.ndarray,
    shape_r_arcsec: np.ndarray,
    shape_e1: np.ndarray,
    shape_e2: np.ndarray,
    z: np.ndarray,
    impute_medians: dict[str, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute exact Pillar 7 scalar node features (spectroscopic-redshift catalog regime).

    Formulas:
      - ``m_r = 22.5 - 2.5 * log10(max(flux_r, 1e-3)) - 2.165 * ebv``
      - ``M_r = m_r - 5 * log10(D_L(z) * 1e5)``
      - ``log_shape_r_kpc = ln(1 + max(shape_r, 0) * (pi / 648000) * D_A(z) * 1000)``
      - ``ellipticity = hypot(shape_e1, shape_e2)``
    Non-finite ``shape_r``, ``shape_e1``, ``shape_e2`` are imputed strictly from Train medians.
    """
    fr = np.asarray(flux_r, dtype=np.float64)
    eb = np.where(np.isfinite(ebv), np.asarray(ebv, dtype=np.float64), 0.0)
    sr = np.asarray(shape_r_arcsec, dtype=np.float64).copy()
    e1 = np.asarray(shape_e1, dtype=np.float64).copy()
    e2 = np.asarray(shape_e2, dtype=np.float64).copy()
    z_arr = np.asarray(z, dtype=np.float64)

    if impute_medians is None:
        medians = {
            "shape_r": float(np.nanmedian(sr[np.isfinite(sr)])) if np.any(np.isfinite(sr)) else 0.0,
            "shape_e1": float(np.nanmedian(e1[np.isfinite(e1)])) if np.any(np.isfinite(e1)) else 0.0,
            "shape_e2": float(np.nanmedian(e2[np.isfinite(e2)])) if np.any(np.isfinite(e2)) else 0.0,
        }
    else:
        medians = dict(impute_medians)

    sr = np.where(np.isfinite(sr), sr, medians["shape_r"])
    e1 = np.where(np.isfinite(e1), e1, medians["shape_e1"])
    e2 = np.where(np.isfinite(e2), e2, medians["shape_e2"])

    d_l = np.maximum(luminosity_distance_mpc(z_arr), 1e-4)
    d_a = np.maximum(angular_diameter_distance_mpc(z_arr), 1e-4)

    m_r = (
        config.LEGACY_AB_ZEROPOINT
        - 2.5 * np.log10(np.maximum(fr, 1e-3))
        - config.EXTINCTION_R_BAND_COEFF * eb
    )
    abs_m_r = m_r - 5.0 * np.log10(d_l * 1e5)
    r_kpc = np.maximum(sr, 0.0) * (np.pi / 648000.0) * d_a * 1000.0
    log_shape_r_kpc = np.log1p(r_kpc)
    ellipticity = np.hypot(e1, e2)

    return (
        {
            "mag_r": m_r.astype(np.float32),
            "abs_mag_r": abs_m_r.astype(np.float32),
            "log_shape_r_kpc": log_shape_r_kpc.astype(np.float32),
            "ellipticity": ellipticity.astype(np.float32),
        },
        medians,
    )


# ---------------------------------------------------------------------------
# 4. Per-Split 3D Comoving Cylindrical Cosmic Web Graph & Interior Core Mask
# ---------------------------------------------------------------------------
def _radec_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_r = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec_r = np.radians(np.asarray(dec_deg, dtype=np.float64))
    return np.stack([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)], axis=1)


def build_cosmic_web_edges(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    z: np.ndarray,
    abs_mag_r: np.ndarray,
    max_rp_mpc: float = config.GNN_MAX_RP_MPC,
    max_dv_kms: float = config.GNN_MAX_DV_KMS,
    max_ang_deg: float = config.GNN_MAX_ANG_PREFILTER_DEG,
    max_k: int = config.GNN_MAX_K_NEIGHBORS,
) -> dict[str, np.ndarray]:
    """Construct undirected per-split 3D comoving cylindrical Cosmic Web edges.

    Criteria:
      1. Unit-sphere cKDTree angular prefilter ``theta <= max_ang_deg``.
      2. Transverse comoving separation ``r_p = D_M(z_bar) * theta <= max_rp_mpc``.
      3. Line-of-sight velocity separation ``|dv| = c * |z_i - z_j| / (1 + z_bar) <= max_dv_kms``.
      4. Retain top ``k <= max_k`` neighbors per node ranked by dimensionless cylinder
         distance ``sqrt((r_p / max_rp_mpc)^2 + (|dv| / max_dv_kms)^2)``, then symmetrize.

    Returns dict:
      - ``edge_index``: ``int64[2, E]``
      - ``edge_attr``: ``float32[E, 4]`` = ``[r_p_mpc, abs_dv_kms/1000, M_r_j - M_r_i, ang_sep_arcmin/60]``
      - ``angular_sep_arcmin``: ``float32[E]``
      - ``comoving_dist_mpc``: ``float32[E]``
      - ``dv_kms``: ``float32[E]``
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    mr = np.asarray(abs_mag_r, dtype=np.float64)
    n = ra.size

    if n < 2:
        return {
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "edge_attr": np.zeros((0, 4), dtype=np.float32),
            "angular_sep_arcmin": np.zeros((0,), dtype=np.float32),
            "comoving_dist_mpc": np.zeros((0,), dtype=np.float32),
            "dv_kms": np.zeros((0,), dtype=np.float32),
        }

    xyz = _radec_to_unit_xyz(ra, dec)
    dm = comoving_distance_mpc(z_arr)
    chord_max = 2.0 * np.sin(0.5 * np.radians(max_ang_deg))
    tree = cKDTree(xyz)
    neighbors_list = tree.query_ball_tree(tree, r=chord_max)

    directed_pairs: dict[tuple[int, int], tuple[float, float, float]] = {}
    for i, nbrs in enumerate(neighbors_list):
        cands: list[tuple[float, int, float, float, float]] = []
        for j in nbrs:
            if j == i:
                continue
            z_bar = 0.5 * (z_arr[i] + z_arr[j])
            abs_dv = config.SPEED_OF_LIGHT_KMS * abs(z_arr[i] - z_arr[j]) / (1.0 + z_bar)
            if abs_dv > max_dv_kms:
                continue
            dot = float(np.clip(np.dot(xyz[i], xyz[j]), -1.0, 1.0))
            theta_rad = float(np.arccos(dot))
            dm_bar = 0.5 * (dm[i] + dm[j])
            rp = dm_bar * theta_rad
            if rp > max_rp_mpc:
                continue
            d_cyl = float(np.hypot(rp / max_rp_mpc, abs_dv / max_dv_kms))
            ang_arcmin = float(np.degrees(theta_rad) * 60.0)
            cands.append((d_cyl, j, rp, abs_dv, ang_arcmin))

        if not cands:
            continue
        cands.sort(key=lambda item: item[0])
        for _, j, rp, abs_dv, ang_arcmin in cands[:max_k]:
            directed_pairs[(i, j)] = (rp, abs_dv, ang_arcmin)
            # Symmetrize undirected graph
            directed_pairs.setdefault((j, i), (rp, abs_dv, ang_arcmin))

    if not directed_pairs:
        return {
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "edge_attr": np.zeros((0, 4), dtype=np.float32),
            "angular_sep_arcmin": np.zeros((0,), dtype=np.float32),
            "comoving_dist_mpc": np.zeros((0,), dtype=np.float32),
            "dv_kms": np.zeros((0,), dtype=np.float32),
        }

    keys = sorted(directed_pairs.keys())
    e = len(keys)
    src = np.empty(e, dtype=np.int64)
    dst = np.empty(e, dtype=np.int64)
    rp_arr = np.empty(e, dtype=np.float32)
    dv_arr = np.empty(e, dtype=np.float32)
    ang_arr = np.empty(e, dtype=np.float32)
    dmr_arr = np.empty(e, dtype=np.float32)

    for idx, (i, j) in enumerate(keys):
        rp, abs_dv, ang_arcmin = directed_pairs[(i, j)]
        src[idx] = i
        dst[idx] = j
        rp_arr[idx] = rp
        dv_arr[idx] = abs_dv
        ang_arr[idx] = ang_arcmin
        dmr_arr[idx] = float(mr[j] - mr[i])

    edge_index = np.stack([src, dst], axis=0)
    edge_attr = np.stack(
        [rp_arr, dv_arr / np.float32(1000.0), dmr_arr, ang_arr / np.float32(60.0)],
        axis=1,
    ).astype(np.float32)

    return {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "angular_sep_arcmin": ang_arr,
        "comoving_dist_mpc": rp_arr,
        "dv_kms": dv_arr,
    }


def compute_interior_core_mask(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    z: np.ndarray,
    split_tiles: tuple[int, ...] | list[int],
    z_max: float = config.GNN_INTERIOR_Z_MAX,
    min_boundary_mpc: float = config.GNN_INTERIOR_BOUNDARY_MPC,
) -> np.ndarray:
    """Flag galaxies in the boundary-untruncated interior volume-limited core.

    A galaxy is in the interior core iff ``z <= z_max`` and its transverse comoving
    distance to the exterior perimeter of ``split_tiles`` is ``>= min_boundary_mpc``.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    if ra.size == 0:
        return np.zeros(0, dtype=bool)

    hp = HEALPix(nside=config.HEALPIX_NSIDE, order="nested")
    tile_set = {int(t) for t in split_tiles}

    # Exterior boundary tiles = neighbours of split_tiles that are NOT in split_tiles
    exterior_tiles: set[int] = set()
    for t in tile_set:
        nbrs = hp.neighbours(t)
        for nb in np.asarray(nbrs).ravel():
            if int(nb) >= 0 and int(nb) not in tile_set:
                exterior_tiles.add(int(nb))

    if not exterior_tiles:
        return z_arr <= z_max

    ext_xyz = _tile_boundary_xyz(sorted(exterior_tiles), nside=config.HEALPIX_NSIDE, step=6)
    gal_xyz = _radec_to_unit_xyz(ra, dec)
    tree = cKDTree(ext_xyz)
    chord_dist, _ = tree.query(gal_xyz, k=1)
    theta_rad = 2.0 * np.arcsin(np.clip(0.5 * chord_dist, 0.0, 1.0))
    dist_mpc = comoving_distance_mpc(z_arr) * theta_rad
    return (z_arr <= z_max) & (dist_mpc >= min_boundary_mpc)
