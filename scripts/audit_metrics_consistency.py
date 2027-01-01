"""Cross-repo metric, manifest, hygiene, and README consistency auditor for CosmoSight.

Modes:
- --sync  : rewrite <!-- metric:<key> -->...<!-- /metric --> spans in README.md from dl_metrics.json.
- --check : validate dl_metrics.json schema, manifest caps, zero hardcoded Research Lab metrics,
            zero violet #8B5CF6, zero <Link href="/">, real landing.html obj_ids, and README parity.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import duckdb

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.schemas import ResearchBenchmarksResponse

ARTIFACTS_DIR = ROOT / "data_artifacts"
METRICS_PATH = ARTIFACTS_DIR / "benchmarks" / "dl_metrics.json"
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.sha256.json"
SKY_PARQUET = ARTIFACTS_DIR / "catalog" / "sky_showcase.parquet"
LANDING_HTML = ROOT / "frontend" / "public" / "landing.html"
README_PATH = ROOT / "README.md"

MAX_BUNDLE_BYTES = 314_572_800
MAX_FILE_COUNT = 25

HARDCODE_RE = re.compile(
    r"""(?:"|')?(?:macro_f1|merger_pr_auc|recall_at_1pct_fpr|sigma_nmad|latency_ms|coverage_90_pct)(?:"|')?\s*:\s*-?\d"""
)
VIOLET_RE = re.compile(r"#8b5cf6\b", re.IGNORECASE)
LINK_HOME_RE = re.compile(r"""<Link\b[^>]*\bhref\s*=\s*["']\/["']""")
METRIC_SPAN_RE = re.compile(
    r"(<!--\s*metric:([A-Za-z0-9_.\-]+)\s*-->)(.*?)(<!--\s*/metric\s*-->)",
    re.DOTALL,
)


def _check_no_nonfinite(obj: Any, path: str = "root") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            errs.append(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(_check_no_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(_check_no_nonfinite(v, f"{path}[{i}]"))
    return errs


def _find_by_key(entries: list[dict[str, Any]], key: str, value: str, **extra: str) -> dict[str, Any]:
    for e in entries:
        if e.get(key) == value and all(e.get(ek) == ev for ek, ev in extra.items()):
            return e
    raise KeyError(f"Entry {key}={value!r} {extra} not found")


def _build_metric_map(metrics: dict[str, Any], manifest: dict[str, Any]) -> dict[str, str]:
    ds = metrics["datasets"]
    vis = metrics["vision_leaderboard"]
    seq = metrics["sequence_leaderboard"]
    ssl = metrics["ssl_label_efficiency"]
    clip = metrics["astroclip"]
    gen = metrics["generative_anomaly"]
    mdn = metrics["uncertainty_mdn"]
    gnn = metrics["gnn_leaderboard"]
    ox = metrics["onnx_quantization"]

    cn_s = _find_by_key(vis, "model", "ConvNeXt-Small")
    cn_t = _find_by_key(vis, "model", "ConvNeXt-Tiny (Serving)")
    vit_mae = _find_by_key(vis, "model", "ViT-Small (MAE Pretrained)")
    vit_scr = _find_by_key(vis, "model", "ViT-Small (Scratch)")
    hog = _find_by_key(vis, "model", "HOG/CAS + LightGBM")

    bls = _find_by_key(seq, "model", "BLS + LightGBM Baseline")
    ptst = _find_by_key(seq, "model", "PatchTST Transformer")
    r1d = _find_by_key(seq, "model", "Dual-View 1D-ResNet")

    g_mlp_full = _find_by_key(gnn, "model", "Isolated Node-MLP", regime="full_test")
    g_sage_full = _find_by_key(gnn, "model", "Residual GraphSAGE", regime="full_test")
    g_gat_full = _find_by_key(gnn, "model", "Residual GATv2 Cosmic Web", regime="full_test")
    g_mlp_core = _find_by_key(gnn, "model", "Isolated Node-MLP", regime="interior_core")
    g_sage_core = _find_by_key(gnn, "model", "Residual GraphSAGE", regime="interior_core")
    g_gat_core = _find_by_key(gnn, "model", "Residual GATv2 Cosmic Web", regime="interior_core")
    g_mlp_phot = _find_by_key(gnn, "model", "Isolated Node-MLP (Photometric)", regime="photometric_ablation")
    g_gat_phot = _find_by_key(gnn, "model", "Residual GATv2 (Photometric)", regime="photometric_ablation")

    ox_cn = _find_by_key(ox, "model_key", "vision_convnext_tiny")
    ox_ac = _find_by_key(ox, "model_key", "astroclip_img")
    ox_pt = _find_by_key(ox, "model_key", "transit_patchtst")
    ox_r1 = _find_by_key(ox, "model_key", "transit_resnet1d")
    ox_dn = _find_by_key(ox, "model_key", "vae_denoiser")
    ox_md = _find_by_key(ox, "model_key", "redshift_mdn")

    idx_10 = ssl["fractions_pct"].index(10)
    idx_100 = ssl["fractions_pct"].index(100)

    return {
        "bundle_files": str(manifest["file_count"]),
        "bundle_mb": f"{manifest['total_mb']:.2f} MiB",
        "ort_version": str(manifest["onnxruntime_version"]),
        "opset_version": str(manifest["onnx_opset_version"]),
        "healpix_gap": f"{ds['min_boundary_gap_deg']:.4f} deg",
        "mmu_splits": f"{ds['mmu_counts']['train']:,} / {ds['mmu_counts']['val']:,} / {ds['mmu_counts']['test']:,}",
        "gz10_splits": f"{ds['gz10_counts']['train']:,} / {ds['gz10_counts']['val']:,} / {ds['gz10_counts']['test']:,}",
        "tess_splits": f"{ds['tess_counts']['train']:,} / {ds['tess_counts']['val']:,} / {ds['tess_counts']['test']:,}",
        "tess_stars": f"{ds['tess_counts']['unique_stars']:,}",
        "sky_overlap": str(ds["sky_leakage_overlap_count"]),
        "star_overlap": str(ds["star_leakage_overlap_count"]),
        # Vision
        "vis_cns_f1": f"{cn_s['macro_f1']:.4f}",
        "vis_cns_acc": f"{cn_s['top1_acc']:.4f}",
        "vis_cns_pr": f"{cn_s['merger_pr_auc']:.4f}",
        "vis_cns_ece": f"{cn_s['ece']:.4f}",
        "vis_cnt_f1": f"{cn_t['macro_f1']:.4f}",
        "vis_cnt_acc": f"{cn_t['top1_acc']:.4f}",
        "vis_cnt_pr": f"{cn_t['merger_pr_auc']:.4f}",
        "vis_cnt_ece": f"{cn_t['ece']:.4f}",
        "vis_mae_f1": f"{vit_mae['macro_f1']:.4f}",
        "vis_mae_pr": f"{vit_mae['merger_pr_auc']:.4f}",
        "vis_scr_f1": f"{vit_scr['macro_f1']:.4f}",
        "vis_scr_pr": f"{vit_scr['merger_pr_auc']:.4f}",
        "vis_hog_f1": f"{hog['macro_f1']:.4f}",
        "vis_hog_acc": f"{hog['top1_acc']:.4f}",
        "vis_hog_pr": f"{hog['merger_pr_auc']:.4f}",
        "vis_hog_ece": f"{hog['ece']:.4f}",
        # SSL
        "ssl_10_mae": f"{ssl['mae_finetune_macro_f1'][idx_10]:.4f}",
        "ssl_10_scr": f"{ssl['scratch_vit_macro_f1'][idx_10]:.4f}",
        "ssl_10_delta": f"+{(ssl['mae_finetune_macro_f1'][idx_10] - ssl['scratch_vit_macro_f1'][idx_10]) * 100:.1f} pts",
        "ssl_100_mae": f"{ssl['mae_finetune_macro_f1'][idx_100]:.4f}",
        "ssl_100_scr": f"{ssl['scratch_vit_macro_f1'][idx_100]:.4f}",
        "ssl_knn20": f"{ssl['mae_knn20_acc']:.4f}",
        # Sequence
        "seq_bls_pr": f"{bls['pr_auc']:.4f}",
        "seq_bls_roc": f"{bls['roc_auc']:.4f}",
        "seq_bls_r1": f"{bls['recall_at_1pct_fpr']:.4f}",
        "seq_bls_f1": f"{bls['macro_f1']:.4f}",
        "seq_ptst_pr": f"{ptst['pr_auc']:.4f}",
        "seq_ptst_roc": f"{ptst['roc_auc']:.4f}",
        "seq_ptst_r1": f"{ptst['recall_at_1pct_fpr']:.4f}",
        "seq_ptst_f1": f"{ptst['macro_f1']:.4f}",
        "seq_r1d_pr": f"{r1d['pr_auc']:.4f}",
        "seq_r1d_roc": f"{r1d['roc_auc']:.4f}",
        "seq_r1d_r1": f"{r1d['recall_at_1pct_fpr']:.4f}",
        "seq_r1d_f1": f"{r1d['macro_f1']:.4f}",
        # AstroCLIP
        "clip_i2s_r1": f"{clip['i2s_recall_at_1'] * 100:.2f}%",
        "clip_i2s_r5": f"{clip['i2s_recall_at_5'] * 100:.2f}%",
        "clip_i2s_r10": f"{clip['i2s_recall_at_10'] * 100:.2f}%",
        "clip_i2s_medr": f"{clip['i2s_med_rank']:.1f}",
        "clip_s2i_r1": f"{clip['s2i_recall_at_1'] * 100:.2f}%",
        "clip_s2i_r5": f"{clip['s2i_recall_at_5'] * 100:.2f}%",
        "clip_s2i_r10": f"{clip['s2i_recall_at_10'] * 100:.2f}%",
        "clip_s2i_medr": f"{clip['s2i_med_rank']:.1f}",
        "clip_knn_nmad": f"{clip['redshift_knn_sigma_nmad']:.4f}",
        "clip_mlp_nmad": f"{clip['redshift_mlp_sigma_nmad']:.4f}",
        "clip_r2": f"{clip['redshift_r2']:.4f}",
        "clip_outlier": f"{clip['redshift_outlier_rate_pct']:.2f}%",
        # Generative & Anomaly
        "gen_psnr": f"{gen['denoiser_psnr_db']:.2f} dB",
        "gen_ssim": f"{gen['denoiser_ssim']:.3f}",
        "gen_flux_err": f"{gen['denoiser_flux_err_pct']:.3f}%",
        "gen_3sig_aef1": f"{gen['anomaly_3sig_aef_1pct']:.2f}x",
        "gen_3sig_aef5": f"{gen['anomaly_3sig_aef_5pct']:.2f}x",
        "gen_2sig_aef1": f"{gen['anomaly_2sig_live_aef_1pct']:.2f}x",
        "gen_2sig_aef5": f"{gen['anomaly_2sig_live_aef_5pct']:.2f}x",
        # MDN
        "mdn_nll": f"{mdn['nll']:.3f}",
        "mdn_crps": f"{mdn['crps']:.4f}",
        "mdn_cov90": f"{mdn['coverage_90_pct']:.2f}%",
        "mdn_sharp": f"{mdn['hdi90_sharpness']:.4f}",
        "mdn_bimodal": f"{mdn['bimodal_fraction_pct']:.2f}%",
        "mdn_pit_w1": f"{mdn['pit_w1']:.4f}",
        # GNN
        "gnn_full_mlp_auc": f"{g_mlp_full['auroc']:.4f}",
        "gnn_full_mlp_f1": f"{g_mlp_full['f1']:.4f}",
        "gnn_full_sage_auc": f"{g_sage_full['auroc']:.4f}",
        "gnn_full_sage_f1": f"{g_sage_full['f1']:.4f}",
        "gnn_full_gat_auc": f"{g_gat_full['auroc']:.4f}",
        "gnn_full_gat_f1": f"{g_gat_full['f1']:.4f}",
        "gnn_core_mlp_auc": f"{g_mlp_core['auroc']:.4f}",
        "gnn_core_sage_auc": f"{g_sage_core['auroc']:.4f}",
        "gnn_core_gat_auc": f"{g_gat_core['auroc']:.4f}",
        "gnn_phot_mlp_auc": f"{g_mlp_phot['auroc']:.4f}",
        "gnn_phot_mlp_f1": f"{g_mlp_phot['f1']:.4f}",
        "gnn_phot_gat_auc": f"{g_gat_phot['auroc']:.4f}",
        "gnn_phot_gat_f1": f"{g_gat_phot['f1']:.4f}",
        # ONNX Serving Models
        "ox_cn_ms": f"{ox_cn['onnx_fp32_ms']:.2f} ms",
        "ox_cn_mb": f"{ox_cn['int8_size_mb']:.2f} MB",
        "ox_cn_delta": f"{ox_cn['metric_delta_pct']:.2f}%",
        "ox_ac_ms": f"{ox_ac['onnx_int8_ms']:.2f} ms",
        "ox_ac_mb": f"{ox_ac['int8_size_mb']:.2f} MB",
        "ox_ac_delta": f"{ox_ac['metric_delta_pct']:.4f}%",
        "ox_pt_ms": f"{ox_pt['onnx_int8_ms']:.2f} ms",
        "ox_pt_mb": f"{ox_pt['int8_size_mb']:.2f} MB",
        "ox_pt_delta": f"+{ox_pt['metric_delta_pct']:.4f}%" if ox_pt["metric_delta_pct"] > 0 else f"{ox_pt['metric_delta_pct']:.4f}%",
        "ox_r1_ms": f"{ox_r1['onnx_int8_ms']:.2f} ms",
        "ox_r1_mb": f"{ox_r1['int8_size_mb']:.2f} MB",
        "ox_dn_ms": f"{ox_dn['onnx_int8_ms']:.2f} ms",
        "ox_dn_mb": f"{ox_dn['int8_size_mb']:.2f} MB",
        "ox_md_ms": f"{ox_md['onnx_int8_ms']:.2f} ms",
        "ox_md_mb": f"{ox_md['int8_size_mb']:.2f} MB",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit CosmoSight metric, manifest, and frontend hygiene.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Fail non-zero on any drift or invariant violation.")
    group.add_argument("--sync", action="store_true", help="Update README.md metric spans from dl_metrics.json.")
    args = parser.parse_args()

    errors: list[str] = []

    # 1. Validate dl_metrics.json against Pydantic schema + non-finite check + zero leakage
    metrics_raw = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ResearchBenchmarksResponse.model_validate(metrics_raw)
    errors.extend(_check_no_nonfinite(metrics_raw))
    if metrics_raw["datasets"]["sky_leakage_overlap_count"] != 0:
        errors.append("sky_leakage_overlap_count != 0")
    if metrics_raw["datasets"]["star_leakage_overlap_count"] != 0:
        errors.append("star_leakage_overlap_count != 0")

    # 2. Validate manifest caps
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if "manifest.sha256.json" in files:
        errors.append("manifest.sha256.json must not list itself")
    if len(files) > MAX_FILE_COUNT:
        errors.append(f"manifest file count {len(files)} > {MAX_FILE_COUNT}")
    if int(manifest["total_bytes"]) >= MAX_BUNDLE_BYTES:
        errors.append(f"manifest total_bytes {manifest['total_bytes']} >= {MAX_BUNDLE_BYTES}")

    # 3. Scan Research Lab for hardcoded numeric metrics
    for folder in (
        ROOT / "frontend" / "src" / "app" / "app" / "research",
        ROOT / "frontend" / "src" / "components" / "research",
    ):
        for fp in sorted(folder.rglob("*")):
            if fp.suffix in {".ts", ".tsx", ".js", ".jsx"}:
                txt = fp.read_text(encoding="utf-8")
                for m in HARDCODE_RE.finditer(txt):
                    errors.append(f"Hardcoded metric in {fp.relative_to(ROOT)}: {m.group(0)!r}")

    # 4. Scan frontend for banned violet #8B5CF6 and <Link href="/">
    scan_targets = list((ROOT / "frontend" / "src").rglob("*")) + [LANDING_HTML]
    for fp in scan_targets:
        if not fp.is_file() or fp.suffix not in {".ts", ".tsx", ".js", ".jsx", ".css", ".html"}:
            continue
        txt = fp.read_text(encoding="utf-8")
        if VIOLET_RE.search(txt):
            errors.append(f"Banned violet #8B5CF6 in {fp.relative_to(ROOT)}")
        if fp.suffix in {".ts", ".tsx", ".js", ".jsx"} and LINK_HOME_RE.search(txt):
            errors.append(f"Forbidden <Link href=\"/\"> in {fp.relative_to(ROOT)} (use native <a>)")

    # 5. Verify landing.html #inspector object IDs exist in sky_showcase.parquet
    landing_txt = LANDING_HTML.read_text(encoding="utf-8")
    m_insp = re.search(
        r"<!-- HYDRATE:INSPECTOR_START -->(.*?)<!-- HYDRATE:INSPECTOR_END -->",
        landing_txt,
        re.DOTALL,
    )
    if not m_insp:
        errors.append("Missing HYDRATE:INSPECTOR markers in landing.html")
    else:
        row_ids = re.findall(r'class="ui-win__who cs-mono">([^<]+)<', m_insp.group(1))
        if len(row_ids) < 10:
            errors.append(f"Expected >= 10 hydrated inspector rows in landing.html, found {len(row_ids)}")
        elif SKY_PARQUET.is_file():
            con = duckdb.connect()
            existing = {
                r[0]
                for r in con.execute(
                    f"SELECT obj_id FROM read_parquet('{SKY_PARQUET}')"
                ).fetchall()
            }
            con.close()
            missing_ids = [oid for oid in row_ids if oid not in existing]
            if missing_ids:
                errors.append(f"landing.html references unknown obj_id(s): {missing_ids}")

    # 6. Sync or check README.md metric markers
    metric_map = _build_metric_map(metrics_raw, manifest)
    readme_txt = README_PATH.read_text(encoding="utf-8")
    if args.sync:
        unknown_keys: list[str] = []

        def _replace(match: re.Match[str]) -> str:
            k = match.group(2)
            if k not in metric_map:
                unknown_keys.append(k)
                return match.group(0)
            return f"{match.group(1)}{metric_map[k]}{match.group(4)}"

        synced = METRIC_SPAN_RE.sub(_replace, readme_txt)
        if unknown_keys:
            errors.append(f"Unknown README metric key(s): {sorted(set(unknown_keys))}")
        else:
            README_PATH.write_text(synced, encoding="utf-8")
    else:
        found_spans = 0
        for match in METRIC_SPAN_RE.finditer(readme_txt):
            found_spans += 1
            k = match.group(2)
            cur = match.group(3).strip()
            if k not in metric_map:
                errors.append(f"Unknown README metric key: {k}")
            elif cur != metric_map[k]:
                errors.append(f"README metric drift for '{k}': got '{cur}', expected '{metric_map[k]}'")
        if found_spans == 0:
            errors.append("No <!-- metric:... --> spans found in README.md")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2), file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "mode": "sync" if args.sync else "check",
                "metric_keys_available": len(metric_map),
                "readme_spans": len(list(METRIC_SPAN_RE.finditer(README_PATH.read_text(encoding="utf-8")))),
                "bundle_mb": manifest["total_mb"],
                "file_count": manifest["file_count"],
                "sky_leakage_overlap_count": metrics_raw["datasets"]["sky_leakage_overlap_count"],
                "star_leakage_overlap_count": metrics_raw["datasets"]["star_leakage_overlap_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
