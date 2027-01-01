"""Verify or hydrate CosmoSight serving artifacts against data_artifacts/manifest.sha256.json.

Supports four artifact sources:
- --verify-only: verify every listed local file exists and matches exact byte count + SHA256.
- --gcs-bucket <bucket> [--gcs-prefix <prefix>]: download missing/mismatched files from
  Google Cloud Storage (uses GCE/Cloud Build metadata token when running in GCP, else public HTTPS).
- --repo-id <hf_user>/<dataset> [--revision <rev>]: download from Hugging Face Hub Dataset repo.
- --base-url <https-prefix>: download from any generic HTTPS mirror preserving relative paths.

Zero heavy dependencies (stdlib + optional huggingface_hub only when --repo-id is passed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MAX_BUNDLE_BYTES = 314_572_800  # 300 MiB strict cap
MAX_FILE_COUNT = 25
CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming hash/download


def _sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def _load_manifest(target_dir: Path) -> dict[str, Any]:
    manifest_path = target_dir / "manifest.sha256.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest 'files' mapping is empty or invalid.")
    if "manifest.sha256.json" in files:
        raise ValueError("Manifest must exclude itself from 'files'.")
    if len(files) > MAX_FILE_COUNT:
        raise ValueError(f"Manifest lists {len(files)} files (limit {MAX_FILE_COUNT}).")
    total_declared = sum(int(meta["bytes"]) for meta in files.values())
    if total_declared >= MAX_BUNDLE_BYTES:
        raise ValueError(
            f"Manifest total_bytes ({total_declared}) exceeds 300 MiB cap ({MAX_BUNDLE_BYTES})."
        )
    return manifest


def _fetch_gcp_metadata_token() -> str | None:
    """Return GCE/Cloud Build default service-account OAuth token when running inside GCP."""
    url = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
    req = urllib.request.Request(url, headers={"Metadata-Flavor": "Google"})
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                return str(payload.get("access_token") or "") or None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    return None


def _download_https(url: str, dest: Path, bearer_token: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "cosmosight-hydrate/1.0"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _verify_all(target_dir: Path, files: dict[str, Any]) -> tuple[list[str], list[str], int]:
    missing: list[str] = []
    mismatched: list[str] = []
    total_actual = 0
    for rel, meta in sorted(files.items()):
        p = target_dir / rel
        if not p.is_file():
            missing.append(rel)
            continue
        actual_bytes, actual_sha = _sha256_file(p)
        total_actual += actual_bytes
        if actual_bytes != int(meta["bytes"]) or actual_sha != str(meta["sha256"]):
            mismatched.append(rel)
    return missing, mismatched, total_actual


def _hydrate_missing(
    target_dir: Path,
    to_fetch: list[str],
    *,
    gcs_bucket: str | None,
    gcs_prefix: str,
    repo_id: str | None,
    revision: str,
    base_url: str | None,
) -> None:
    if gcs_bucket:
        prefix = gcs_prefix.strip("/")
        token = _fetch_gcp_metadata_token()
        for rel in to_fetch:
            obj_path = f"{prefix}/{rel}" if prefix else rel
            encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in obj_path.split("/"))
            url = f"https://storage.googleapis.com/{gcs_bucket}/{encoded}"
            print(f"Downloading gs://{gcs_bucket}/{obj_path} -> {target_dir / rel}")
            try:
                _download_https(url, target_dir / rel, bearer_token=token)
            except urllib.error.HTTPError as exc:
                if token and exc.code in (401, 403):
                    # Retry without token in case bucket is public and SA lacks scope
                    _download_https(url, target_dir / rel, bearer_token=None)
                else:
                    raise
        return

    if repo_id:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "huggingface-hub is required for --repo-id hydration. Install requirements-local.txt."
            ) from exc
        for rel in to_fetch:
            print(f"Downloading hf://{repo_id}@{revision}/{rel} -> {target_dir / rel}")
            local_cached = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=rel,
                    revision=revision,
                )
            )
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(local_cached.read_bytes())
        return

    if base_url:
        root = base_url.rstrip("/")
        for rel in to_fetch:
            encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in rel.split("/"))
            url = f"{root}/{encoded}"
            print(f"Downloading {url} -> {target_dir / rel}")
            _download_https(url, target_dir / rel)
        return

    raise RuntimeError("No hydration source provided (--gcs-bucket, --repo-id, or --base-url).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or hydrate CosmoSight serving artifacts.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data_artifacts",
        help="Path to data_artifacts directory.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only verify local files; do not download.")
    parser.add_argument("--gcs-bucket", type=str, default=None, help="GCS bucket name hosting artifacts.")
    parser.add_argument(
        "--gcs-prefix",
        type=str,
        default="cosmosight-artifacts/v1.0.0",
        help="Object prefix inside the GCS bucket.",
    )
    parser.add_argument("--repo-id", type=str, default=None, help="Hugging Face Dataset repo id.")
    parser.add_argument("--revision", type=str, default="v1.0.0", help="Hugging Face revision/tag.")
    parser.add_argument("--base-url", type=str, default=None, help="HTTPS mirror root URL.")
    args = parser.parse_args()

    target_dir = args.target_dir.resolve()
    manifest = _load_manifest(target_dir)
    files: dict[str, Any] = manifest["files"]

    missing, mismatched, total_actual = _verify_all(target_dir, files)
    if (missing or mismatched) and not args.verify_only:
        to_fetch = missing + mismatched
        _hydrate_missing(
            target_dir,
            to_fetch,
            gcs_bucket=args.gcs_bucket,
            gcs_prefix=args.gcs_prefix,
            repo_id=args.repo_id,
            revision=args.revision,
            base_url=args.base_url,
        )
        missing, mismatched, total_actual = _verify_all(target_dir, files)

    if missing or mismatched or total_actual >= MAX_BUNDLE_BYTES:
        print(
            json.dumps(
                {
                    "ok": False,
                    "target_dir": str(target_dir),
                    "missing": missing,
                    "mismatched": mismatched,
                    "total_bytes": total_actual,
                    "max_bytes": MAX_BUNDLE_BYTES,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "target_dir": str(target_dir),
                "verified_files": len(files),
                "total_bytes": total_actual,
                "total_mb": round(total_actual / (1024.0 * 1024.0), 2),
                "onnxruntime_version": manifest.get("onnxruntime_version"),
                "onnx_opset_version": manifest.get("onnx_opset_version"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
