"""Hydrate CosmoSight Surface 1 (frontend/public/landing.html) with real held-out catalog data.

Reads data_artifacts/catalog/{sky_showcase,spectra_showcase,cutouts_showcase}.parquet:
1. Deterministically selects 10 real held-out Test galaxies (diverse morphologies,
   1 bimodal posterior, 1 high-anomaly target, and a clean high-PSNR lead galaxy).
2. Extracts real raw & denoised WebP cutouts for the lead galaxy to
   frontend/public/img/showcase_lead_raw.webp and showcase_lead_denoised.webp.
3. Stamps real DESI object IDs, redshifts, morphology labels, anomaly scores,
   1D optical spectrum SVG polyline (with redshifted vacuum emission markers),
   and 240-bin MDN posterior SVG curve (with 90% HDI shading) into landing.html.
   Intentionally omits raw RA/Dec coordinates to keep landing preview markup concise.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CATALOG_DIR = ROOT / "data_artifacts" / "catalog"
PREPROCESS_CFG = ROOT / "data_artifacts" / "models_onnx" / "preprocess_config.json"
LANDING_HTML = ROOT / "frontend" / "public" / "landing.html"
OUT_IMG_DIR = ROOT / "frontend" / "public" / "img"

SHORT_LABELS = {
    "Disturbed": "Disturbed",
    "Merging": "Merging",
    "Round Smooth": "Round",
    "In-Between Round Smooth": "Smooth",
    "In-between Round Smooth": "Smooth",
    "Cigar-Shaped Smooth": "Cigar",
    "Barred Spiral": "Barred",
    "Unbarred Tight Spiral": "Tight Spiral",
    "Unbarred Loose Spiral": "Loose Spiral",
    "Edge-on without Bulge": "Edge-on",
    "Edge-on with Bulge": "Edge-on Bulge",
}

MORPH_COLORS = {
    0: "#FB7185",
    1: "#F97316",
    2: "#FBBF24",
    3: "#FDE047",
    4: "#A3E635",
    5: "#34D399",
    6: "#2DD4BF",
    7: "#22D3EE",
    8: "#5AB9FC",
    9: "#3B82F6",
}


def _svg_spectrum(
    wavelengths: np.ndarray,
    flux_f16_bytes: bytes,
    ivar_mask: np.ndarray,
    z_true: float,
    width: int = 360,
    height: int = 112,
) -> tuple[str, str]:
    """Return SVG markup for a real 1D DESI optical spectrum + shifted vacuum emission lines."""
    flux = np.frombuffer(flux_f16_bytes, dtype=np.float16).astype(np.float32)
    n = min(len(wavelengths), len(flux), len(ivar_mask))
    wl = wavelengths[:n]
    fl = flux[:n]
    mask = ivar_mask[:n].astype(bool) & np.isfinite(fl)

    if mask.sum() < 20:
        return "", ""

    step = max(1, n // 140)
    idx = np.arange(0, n, step)
    wl_d = wl[idx]
    fl_d = fl[idx]
    ok_d = mask[idx]

    valid_vals = fl[mask]
    lo = float(np.percentile(valid_vals, 2))
    hi = float(np.percentile(valid_vals, 98.5))
    span = max(hi - lo, 1e-4)
    pad_l, pad_r, pad_t, pad_b = 8.0, 8.0, 18.0, 18.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    w_min, w_max = float(wl[0]), float(wl[-1])

    def sx(w: float) -> float:
        return pad_l + (w - w_min) / max(w_max - w_min, 1.0) * pw

    def sy(v: float) -> float:
        t = (v - lo) / span
        t = max(-0.08, min(1.08, t))
        return pad_t + (1.0 - t) * ph

    # Build broken path segments where ivar_mask == 0
    path_parts: list[str] = []
    in_seg = False
    for w, v, ok in zip(wl_d, fl_d, ok_d, strict=True):
        if not ok:
            in_seg = False
            continue
        cmd = "L" if in_seg else "M"
        path_parts.append(f"{cmd}{sx(float(w)):.1f},{sy(float(v)):.1f}")
        in_seg = True
    path_d = " ".join(path_parts)

    lines_rest = [
        ("[OII]", 3728.48),
        ("D4000", 4000.0),
        ("Hβ", 4862.68),
        ("[OIII]", 5008.24),
        ("Hα", 6564.61),
    ]
    markers_svg: list[str] = []
    last_x = -999.0
    for label, rest in lines_rest:
        obs = rest * (1.0 + z_true)
        if 3860.0 <= obs <= 9140.0:
            x = sx(obs)
            y_lbl = 10.0 if (x - last_x) >= 42.0 else 20.0
            last_x = x
            markers_svg.append(
                f'<line x1="{x:.1f}" y1="{pad_t - 4:.1f}" x2="{x:.1f}" y2="{height - pad_b:.1f}" '
                f'stroke="#FBBF24" stroke-width="0.9" stroke-dasharray="2 2" opacity="0.72"/>'
                f'<text x="{x:.1f}" y="{y_lbl:.1f}" fill="#FBBF24" font-size="8.5" '
                f'text-anchor="middle" font-family="JetBrains Mono, monospace">{html.escape(label)}</text>'
            )

    axis_svg = (
        f'<line x1="{pad_l:.1f}" y1="{height - pad_b:.1f}" x2="{width - pad_r:.1f}" y2="{height - pad_b:.1f}" '
        f'stroke="rgba(148,163,184,0.22)" stroke-width="1"/>'
        f'<text x="{pad_l:.1f}" y="{height - 4:.1f}" fill="#8891a1" font-size="8.5" '
        f'font-family="JetBrains Mono, monospace">3800 A</text>'
        f'<text x="{width / 2:.1f}" y="{height - 4:.1f}" fill="#8891a1" font-size="8.5" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace">6500 A</text>'
        f'<text x="{width - pad_r:.1f}" y="{height - 4:.1f}" fill="#8891a1" font-size="8.5" text-anchor="end" '
        f'font-family="JetBrains Mono, monospace">9200 A</text>'
    )
    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="cs-svg" aria-hidden="true">'
        f"{''.join(markers_svg)}"
        f'<path d="{path_d}" fill="none" stroke="#e9edf3" stroke-width="1.25" stroke-linejoin="round"/>'
        f"{axis_svg}"
        f"</svg>"
    )
    # Compact mini sparkline for hero preview window
    mini_svg = (
        f'<svg viewBox="0 0 {width} {height}" class="cs-svg" aria-hidden="true">'
        f"{''.join(markers_svg[:3])}"
        f'<path d="{path_d}" fill="none" stroke="#e9edf3" stroke-width="1.4" stroke-linejoin="round"/>'
        f"</svg>"
    )
    return svg, mini_svg


def _svg_posterior(
    pdf_240: np.ndarray,
    z_true: float,
    z_pred: float,
    hdi_lo: float,
    hdi_hi: float,
    z_min: float = 0.0,
    z_max: float = 0.45,
    width: int = 260,
    height: int = 112,
) -> str:
    """Return SVG markup for a real 240-bin truncated MDN redshift posterior."""
    pdf = np.asarray(pdf_240, dtype=np.float32)
    n = len(pdf)
    z_grid = np.linspace(z_min, z_max, n)
    p_max = max(float(np.max(pdf)), 1e-4)

    pad_l, pad_r, pad_t, pad_b = 8.0, 8.0, 14.0, 18.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def sx(z: float) -> float:
        t = max(0.0, min(1.0, (z - z_min) / (z_max - z_min)))
        return pad_l + t * pw

    def sy(p: float) -> float:
        return pad_t + (1.0 - min(1.0, p / (p_max * 1.08))) * ph

    step = max(1, n // 120)
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)

    pts = [f"{sx(float(z_grid[i])):.1f},{sy(float(pdf[i])):.1f}" for i in idx]
    curve_d = "M" + " L".join(pts)

    # 90% HDI shaded polygon
    hdi_mask = (z_grid >= hdi_lo) & (z_grid <= hdi_hi)
    hdi_idx = np.where(hdi_mask)[0]
    area_svg = ""
    if len(hdi_idx) >= 2:
        hdi_pts = [f"{sx(float(z_grid[i])):.1f},{sy(float(pdf[i])):.1f}" for i in hdi_idx]
        x0 = sx(float(z_grid[hdi_idx[0]]))
        x1 = sx(float(z_grid[hdi_idx[-1]]))
        yb = height - pad_b
        area_d = f"M{x0:.1f},{yb:.1f} L" + " L".join(hdi_pts) + f" L{x1:.1f},{yb:.1f} Z"
        area_svg = f'<path d="{area_d}" fill="rgba(34,211,238,0.22)"/>'

    x_pred = sx(z_pred)
    x_true = sx(z_true)
    y_bot = height - pad_b

    return (
        f'<svg viewBox="0 0 {width} {height}" class="cs-svg" aria-hidden="true">'
        f"{area_svg}"
        f'<path d="{curve_d}" fill="none" stroke="#22D3EE" stroke-width="1.6" stroke-linejoin="round"/>'
        f'<line x1="{x_pred:.1f}" y1="{pad_t:.1f}" x2="{x_pred:.1f}" y2="{y_bot:.1f}" stroke="#5ab9fc" stroke-width="1.2"/>'
        f'<line x1="{x_true:.1f}" y1="{pad_t:.1f}" x2="{x_true:.1f}" y2="{y_bot:.1f}" stroke="#FBBF24" stroke-width="1.1" stroke-dasharray="2 2"/>'
        f'<line x1="{pad_l:.1f}" y1="{y_bot:.1f}" x2="{width - pad_r:.1f}" y2="{y_bot:.1f}" stroke="rgba(148,163,184,0.22)" stroke-width="1"/>'
        f'<text x="{pad_l:.1f}" y="{height - 4:.1f}" fill="#8891a1" font-size="8.5" font-family="JetBrains Mono, monospace">z=0.00</text>'
        f'<text x="{width / 2:.1f}" y="{height - 4:.1f}" fill="#8891a1" font-size="8.5" text-anchor="middle" font-family="JetBrains Mono, monospace">0.22</text>'
        f'<text x="{width - pad_r:.1f}" y="{height - 4:.1f}" fill="#8891a1" font-size="8.5" text-anchor="end" font-family="JetBrains Mono, monospace">0.45</text>'
        f"</svg>"
    )


def _replace_block(content: str, tag: str, replacement: str) -> str:
    start_m = f"<!-- HYDRATE:{tag}_START -->"
    end_m = f"<!-- HYDRATE:{tag}_END -->"
    pattern = re.compile(re.escape(start_m) + r".*?" + re.escape(end_m), re.DOTALL)
    new_block = f"{start_m}\n{replacement}\n{end_m}"
    if not pattern.search(content):
        raise RuntimeError(f"Missing hydration markers for {tag} in {LANDING_HTML}")
    return pattern.sub(lambda _m: new_block, content, count=1)


def main() -> None:
    if not LANDING_HTML.is_file():
        raise FileNotFoundError(f"Landing page not found: {LANDING_HTML}")
    cfg = json.loads(PREPROCESS_CFG.read_text(encoding="utf-8"))
    z_cfg = cfg["redshift_grid"]
    z_min, z_max = float(z_cfg["min"]), float(z_cfg["max"])

    con = duckdb.connect()
    sky_path = str(CATALOG_DIR / "sky_showcase.parquet")
    spec_path = str(CATALOG_DIR / "spectra_showcase.parquet")
    cut_path = str(CATALOG_DIR / "cutouts_showcase.parquet")

    # Select a strong, photogenic spiral/barred galaxy with clean spectrum, good PSNR, and tight z error
    lead_row = con.execute(
        f"""
        SELECT
            s.obj_id, s.z_true, s.z_pred, s.z_aleatoric_std, s.z_epistemic_std,
            s.z_hdi90_low, s.z_hdi90_high, s.z_is_bimodal, s.z_pdf_240,
            s.morphology_id, s.morphology_label, s.morphology_probs,
            s.anomaly_score, s.denoise_psnr_db, s.denoise_flux_err_pct,
            s.dn4000, s.ew_halpha_a,
            sp.wavelength_angstrom, sp.flux_f16, sp.ivar_mask,
            c.raw_webp, c.denoised_webp
        FROM read_parquet('{sky_path}') s
        JOIN read_parquet('{spec_path}') sp USING (obj_id)
        JOIN read_parquet('{cut_path}') c USING (obj_id)
        WHERE s.morphology_id IN (5, 6, 7)
          AND s.z_true BETWEEN 0.04 AND 0.16
          AND abs(s.z_true - s.z_pred) < 0.025
          AND s.denoise_psnr_db > 28.0
          AND s.dn4000 IS NOT NULL
        ORDER BY s.denoise_psnr_db DESC, s.anomaly_score ASC
        LIMIT 1
        """
    ).fetchone()

    if lead_row is None:
        lead_row = con.execute(
            f"""
            SELECT
                s.obj_id, s.z_true, s.z_pred, s.z_aleatoric_std, s.z_epistemic_std,
                s.z_hdi90_low, s.z_hdi90_high, s.z_is_bimodal, s.z_pdf_240,
                s.morphology_id, s.morphology_label, s.morphology_probs,
                s.anomaly_score, s.denoise_psnr_db, s.denoise_flux_err_pct,
                s.dn4000, s.ew_halpha_a,
                sp.wavelength_angstrom, sp.flux_f16, sp.ivar_mask,
                c.raw_webp, c.denoised_webp
            FROM read_parquet('{sky_path}') s
            JOIN read_parquet('{spec_path}') sp USING (obj_id)
            JOIN read_parquet('{cut_path}') c USING (obj_id)
            ORDER BY s.denoise_psnr_db DESC
            LIMIT 1
            """
        ).fetchone()

    assert lead_row is not None, "No showcase rows found"
    (
        lead_id, z_true, z_pred, z_ale, z_epi, hdi_lo, hdi_hi, is_bi, pdf_240,
        m_id, m_label, m_probs, anom_score, psnr_db, flux_err_pct, dn4000, ew_ha,
        wl_arr, flux_bytes, ivar_arr, raw_webp, den_webp,
    ) = lead_row

    # Export real telescope cutouts for Surface 1
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_IMG_DIR / "showcase_lead_raw.webp").write_bytes(bytes(raw_webp))
    (OUT_IMG_DIR / "showcase_lead_denoised.webp").write_bytes(bytes(den_webp))

    # Build 10 diverse held-out Test galaxy rows (lead + 1 bimodal + 1 high anomaly + 7 diverse classes)
    rows_by_id: dict[str, tuple] = {}
    lead_summary = (lead_id, float(z_true), float(z_pred), int(m_id), str(m_label), float(anom_score), bool(is_bi))
    rows_by_id[lead_id] = lead_summary

    extra_queries = [
        f"SELECT obj_id, z_true, z_pred, morphology_id, morphology_label, anomaly_score, z_is_bimodal FROM read_parquet('{sky_path}') WHERE z_is_bimodal = true ORDER BY anomaly_score DESC LIMIT 2",
        f"SELECT obj_id, z_true, z_pred, morphology_id, morphology_label, anomaly_score, z_is_bimodal FROM read_parquet('{sky_path}') ORDER BY anomaly_score DESC LIMIT 2",
        f"SELECT obj_id, z_true, z_pred, morphology_id, morphology_label, anomaly_score, z_is_bimodal FROM read_parquet('{sky_path}') QUALIFY row_number() OVER (PARTITION BY morphology_id ORDER BY abs(z_true - z_pred) ASC) = 1 ORDER BY morphology_id",
    ]
    for q in extra_queries:
        for r in con.execute(q).fetchall():
            oid = str(r[0])
            if oid not in rows_by_id and len(rows_by_id) < 10:
                rows_by_id[oid] = (oid, float(r[1]), float(r[2]), int(r[3]), str(r[4]), float(r[5]), bool(r[6]))

    selected = list(rows_by_id.values())[:10]
    con.close()

    spec_svg, mini_spec_svg = _svg_spectrum(
        np.asarray(wl_arr, dtype=np.float32),
        bytes(flux_bytes),
        np.asarray(ivar_arr, dtype=np.int64),
        float(z_true),
    )
    post_svg = _svg_posterior(
        np.asarray(pdf_240, dtype=np.float32),
        float(z_true),
        float(z_pred),
        float(hdi_lo),
        float(hdi_hi),
        z_min=z_min,
        z_max=z_max,
    )

    # Top-3 morphology probabilities for lead galaxy
    gz_classes = list(cfg["taxonomies"]["gz10_classes"])
    probs_arr = np.asarray(m_probs, dtype=np.float32)
    top3_idx = np.argsort(-probs_arr)[:3]
    morph_bars_html = "\n".join(
        f'<div class="cs-bar"><span>{html.escape(gz_classes[int(i)])}</span>'
        f'<i class="cs-bar__track"><b style="width:{probs_arr[int(i)] * 100:.1f}%;background:{MORPH_COLORS.get(int(i), "#5ab9fc") if k == 0 else "#475569"}"></b></i>'
        f'<span class="cs-mono">{probs_arr[int(i)] * 100:.1f}%</span></div>'
        for k, i in enumerate(top3_idx)
    )

    # Build Hero window compact 2-pane preview HTML (zero RA/Dec coordinates)
    hero_list_rows = "\n".join(
        f'<div class="cs-hrow{" is-on" if i == 0 else ""}">'
        f'<i class="cs-dot" style="background:{MORPH_COLORS.get(r[3], "#5ab9fc")}"></i>'
        f'<span class="cs-hrow__id cs-mono">{html.escape(r[0])}</span>'
        f'<span class="cs-hrow__z cs-mono">z {r[1]:.3f}</span>'
        f'<span class="cs-hrow__sub">{html.escape(SHORT_LABELS.get(r[4], r[4]))}</span>'
        f"</div>"
        for i, r in enumerate(selected[:4])
    )
    hero_html = f"""        <div class="ly-piece d-win d-win--dark cs-herowin" aria-hidden="true">
          <div class="d-win__bar"><span class="d-win__dots"><i></i><i></i><i></i></span><span class="cs-mono">{html.escape(lead_id)}</span><span>{html.escape(str(m_label))}</span><span class="sp"></span><span class="cs-mono">z {float(z_true):.4f}</span></div>
          <div class="d-win__body cs-herowin__body">
            <div class="cs-hlist">
{hero_list_rows}
            </div>
            <div class="cs-hdetail">
              <div class="cs-hdetail__top">
                <img src="/img/showcase_lead_raw.webp" alt="DESI Legacy galaxy cutout" width="84" height="84" class="cs-thumb">
                <div class="cs-hdetail__meta">
                  <div class="cs-hdetail__label">{html.escape(str(m_label))}</div>
                  <div class="cs-hdetail__nums cs-mono">PSNR {float(psnr_db):.1f} dB &middot; Flux err {float(flux_err_pct):.2f}%</div>
                  <div class="cs-hdetail__nums cs-mono">MDN z {float(z_pred):.4f} (&sigma; {float(z_ale):.3f})</div>
                </div>
              </div>
              <div class="cs-hdetail__spec" data-ly-steps="900">
                {mini_spec_svg}
              </div>
            </div>
          </div>
        </div>"""

    # Build #inspector app-frame list rows (10 real held-out Test rows, zero RA/Dec!)
    inspector_rows = "\n".join(
        f'              <li class="ui-win__row{" is-on" if i == 0 else ""}" data-row>'
        f'<span class="ui-avatar" style="background:{MORPH_COLORS.get(r[3], "#5ab9fc")};color:#0a0d14">{html.escape(SHORT_LABELS.get(r[4], r[4])[:2].upper())}</span>'
        f'<span class="ui-win__who cs-mono">{html.escape(r[0])}</span>'
        f'<span class="ui-win__sub">{html.escape(r[4])} &middot; z {r[1]:.4f}</span>'
        f'<span class="ui-win__st{" is-you" if r[6] else (" is-done" if i == 0 else "")}" data-st>{"Bimodal" if r[6] else ("Active" if i == 0 else f"anom {r[5]:.2f}")}</span>'
        f'<span class="ui-win__age cs-mono">{r[2]:.3f}</span></li>'
        for i, r in enumerate(selected)
    )

    dn_str = f"{float(dn4000):.2f}" if dn4000 is not None else "n/a"
    ew_str = f"{float(ew_ha):.1f} A" if ew_ha is not None else "n/a"

    inspector_html = f"""      <div class="ui app fill" role="img" aria-label="CosmoSight galaxy inspector displaying {len(selected)} held-out test galaxies, DESI Legacy cutouts, optical spectrum and redshift posterior" data-ui-pause-host>
        <div class="app__pane app__pane--list">
          <div class="ui ui-panel ui-win" data-ui="window" data-open="Test" data-work="Scoring" data-done="Active" data-ui-still>
            <div class="ui-win__bar">
              <span class="ui-dots" aria-hidden="true"><i></i><i></i><i></i></span>
              <span class="ui-win__crumb">Catalog <i>/</i> <b>Held-out test</b></span>
              <span class="ui-spacer"></span>
              <span class="ui-win__search" aria-hidden="true"><span class="ui-win__ph">4,000 galaxies</span></span>
            </div>
            <div class="ui-win__body">
              <div class="ui-win__main" style="grid-column:1 / -1">
                <div class="ui-win__cols" aria-hidden="true"><span>Object ID</span><span>Morphology</span><span>State</span><span>z_pred</span></div>
                <ul class="ui-win__rows">
{inspector_rows}
                </ul>
              </div>
            </div>
          </div>
        </div>
        <div class="app__pane app__pane--open cs-insp" data-ui-loop>
          <div class="cs-insp__bar">
            <span class="cs-mono cs-insp__id">{html.escape(lead_id)}</span>
            <span class="cs-insp__cls">{html.escape(str(m_label))}</span>
            <span class="ui-spacer"></span>
            <span class="cs-mono cs-insp__stat">z_true {float(z_true):.4f}</span>
            <span class="cs-mono cs-insp__stat">DN4000 {dn_str}</span>
          </div>
          <div class="cs-insp__grid">
            <div class="cs-cutouts">
              <figure class="cs-cut">
                <img src="/img/showcase_lead_raw.webp" alt="Raw Lupton asinh cutout of {html.escape(lead_id)}" width="128" height="128">
                <span class="cs-mono cs-cut__tag">Raw</span>
              </figure>
              <figure class="cs-cut">
                <img src="/img/showcase_lead_denoised.webp" alt="Denoised U-Net reconstruction of {html.escape(lead_id)}" width="128" height="128">
                <span class="cs-mono cs-cut__tag">Denoised {float(psnr_db):.1f} dB</span>
              </figure>
            </div>
            <div class="cs-bars">
              <div class="cs-subhead">ConvNeXt-Tiny morphology</div>
              {morph_bars_html}
              <div class="cs-meta-line cs-mono">Flux err {float(flux_err_pct):.2f}% &middot; EW(H&alpha;) {ew_str} &middot; Anomaly {float(anom_score):.2f}</div>
            </div>
          </div>
          <div class="cs-charts">
            <div class="cs-chartbox">
              <div class="cs-subhead">DESI optical spectrum <span class="cs-mono">3800 to 9200 A</span></div>
              {spec_svg}
            </div>
            <div class="cs-chartbox">
              <div class="cs-subhead">MDN redshift posterior <span class="cs-mono">90% HDI [{float(hdi_lo):.3f}, {float(hdi_hi):.3f}]</span></div>
              {post_svg}
            </div>
          </div>
        </div>
      </div>"""

    text = LANDING_HTML.read_text(encoding="utf-8")
    text = _replace_block(text, "HERO", hero_html)
    text = _replace_block(text, "INSPECTOR", inspector_html)
    LANDING_HTML.write_text(text, encoding="utf-8")
    print(f"Hydrated {LANDING_HTML} with lead={lead_id}, {len(selected)} test rows, z_true={float(z_true):.4f}, PSNR={float(psnr_db):.2f} dB")


if __name__ == "__main__":
    main()
