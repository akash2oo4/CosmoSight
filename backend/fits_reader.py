"""Hardened zero-dependency pure-Python + NumPy FITS 4.0 uncompressed image reader.

Eliminates ``astropy.io.fits`` (~55 MB RSS savings) while supporting:
- Bounded ``.fits.gz`` stdlib gzip decompression (aborts at ``> max_decompressed_bytes``).
- Primary and Multi-Extension FITS (MEF) uncompressed ``IMAGE`` HDUs up to 16 HDUs.
- Exact FITS 4.0 HDU data-block alignment skipping empty primary HDUs and ``BINTABLE`` /
  heap extensions via ``(abs(BITPIX) // 8) * GCOUNT * (PCOUNT + prod(NAXIS_k))``.
- Explicit ``ZIMAGE=T`` compressed-tile rejection (HTTP 422).
- Pre-allocation pixel-bomb check (``prod(NAXIS_k) <= 16,777,216`` -> HTTP 413).
- Integer ``BLANK`` masking to ``NaN`` and ``float64`` ``BSCALE``/``BZERO`` scaling before
  casting to ``float32``.
- 4-band DR10 ``(g, r, i, z)`` slicing to ``(g, r, z)`` (channels ``[0, 1, 3]`` or ``BANDS``
  header), 3-band ``(g, r, z)``, and 2D/1-band replication with structured warnings.
"""

from __future__ import annotations

import gzip
import io
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.config import APIError

FITS_BLOCK_BYTES = 2880
FITS_CARD_BYTES = 80
MAX_HDUS = 16
MAX_PIXELS = 16_777_216  # 4096 x 4096 pixel bomb ceiling
GZIP_MAGIC = b"\x1f\x8b"
FITS_MAGIC = b"SIMPLE  ="

_BITPIX_DTYPE: dict[int, str] = {
    8: ">u1",
    16: ">i2",
    32: ">i4",
    -32: ">f4",
    -64: ">f8",
}


@dataclass(slots=True)
class FitsImageResult:
    """Normalized 3-band ``(g, r, z)`` linear float32 flux cube parsed from FITS 4.0."""

    flux_grz: np.ndarray  # float32[3, H, W]
    input_format: str     # "fits_2d" | "fits_3d" | "fits_4d_sliced"
    original_shape: list[int]
    warnings: list[str] = field(default_factory=list)
    header: dict[str, Any] = field(default_factory=dict)


def _decompress_gzip_bounded(raw_bytes: bytes, max_bytes: int) -> bytes:
    """Decompress gzipped FITS payload while rejecting decompression bombs (> max_bytes)."""
    chunks: list[bytes] = []
    total = 0
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
            while True:
                chunk = gz.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise APIError(
                        status_code=413,
                        code="FILE_TOO_LARGE",
                        message=f"Decompressed .fits.gz payload exceeds the {max_bytes:,}-byte limit.",
                        detail={"max_bytes": max_bytes},
                    )
                chunks.append(chunk)
    except APIError:
        raise
    except (OSError, EOFError, ValueError) as exc:
        raise APIError(
            status_code=400,
            code="INVALID_GZIP_FITS",
            message="Uploaded .fits.gz file could not be decompressed.",
            detail={"reason": str(exc)},
        ) from exc
    return b"".join(chunks)


def _parse_card_value(raw_val: str) -> Any:
    """Parse FITS 4.0 card value (string, bool, int, or float) stripping inline comments."""
    val = raw_val.strip()
    if not val:
        return None
    if val.startswith("'"):
        # FITS string: enclosed in single quotes, escaped single quotes doubled ('')
        out_chars: list[str] = []
        i = 1
        while i < len(val):
            ch = val[i]
            if ch == "'":
                if i + 1 < len(val) and val[i + 1] == "'":
                    out_chars.append("'")
                    i += 2
                    continue
                break
            out_chars.append(ch)
            i += 1
        return "".join(out_chars).strip()

    # Strip FITS comment starting at '/'
    if "/" in val:
        val = val.split("/", 1)[0].strip()
    if val == "T":
        return True
    if val == "F":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val.replace("D", "E").replace("d", "e"))
    except ValueError:
        return val


def _read_hdu_header(buf: bytes, offset: int) -> tuple[dict[str, Any], int]:
    """Read 2880-byte FITS header blocks until exact ``END     `` 8-byte card."""
    headers: dict[str, Any] = {}
    pos = offset
    n_bytes = len(buf)

    while pos + FITS_BLOCK_BYTES <= n_bytes:
        block = buf[pos : pos + FITS_BLOCK_BYTES]
        pos += FITS_BLOCK_BYTES
        for c_off in range(0, FITS_BLOCK_BYTES, FITS_CARD_BYTES):
            card = block[c_off : c_off + FITS_CARD_BYTES]
            if card[:8] == b"END     ":
                return headers, pos
            if card[8:10] == b"= ":
                key = card[:8].decode("ascii", errors="ignore").strip()
                val_str = card[10:].decode("ascii", errors="ignore")
                if key:
                    headers[key] = _parse_card_value(val_str)

    raise APIError(
        status_code=400,
        code="TRUNCATED_FITS",
        message="FITS header terminated unexpectedly before END card.",
    )


def _select_4band_grz_indices(header: dict[str, Any]) -> tuple[list[int], str]:
    """Resolve (g, r, z) channel indices from a 4-band FITS cube (default DR10 [0, 1, 3])."""
    bands_raw = header.get("BANDS") or header.get("FILTERS") or header.get("FILTER")
    if isinstance(bands_raw, str):
        tokens = [t.strip().lower().split("-")[-1] for t in bands_raw.replace(";", ",").replace(" ", ",").split(",") if t.strip()]
        if len(tokens) == 4 and all(b in tokens for b in ("g", "r", "z")):
            idxs = [tokens.index("g"), tokens.index("r"), tokens.index("z")]
            return idxs, f"4-band FITS cube sliced to (g, r, z) channels {idxs} from header BANDS."
    return [0, 1, 3], "4-band FITS cube sliced to (g, r, z) channels [0, 1, 3]."


def read_fits_image(
    raw_bytes: bytes,
    max_decompressed_bytes: int = 5_242_880,
) -> FitsImageResult:
    """Parse an uncompressed Primary or MEF FITS 4.0 image (or ``.fits.gz``) into ``float32[3, H, W]``."""
    payload = raw_bytes
    if payload.startswith(GZIP_MAGIC):
        payload = _decompress_gzip_bounded(payload, max_bytes=max_decompressed_bytes)

    if len(payload) < FITS_BLOCK_BYTES or not payload.startswith(FITS_MAGIC):
        raise APIError(
            status_code=400,
            code="INVALID_FITS_HEADER",
            message="File is not a valid FITS 4.0 file (missing SIMPLE = header).",
        )

    offset = 0
    saw_compressed = False

    for hdu_idx in range(MAX_HDUS):
        if offset >= len(payload):
            break
        if offset + FITS_BLOCK_BYTES > len(payload):
            raise APIError(
                status_code=400,
                code="TRUNCATED_FITS",
                message="Truncated FITS block while scanning HDUs.",
            )

        hdr, data_start = _read_hdu_header(payload, offset)
        xtension = str(hdr.get("XTENSION", "")).strip().upper()
        bitpix = int(hdr.get("BITPIX", 0))
        naxis = int(hdr.get("NAXIS", 0))
        pcount = int(hdr.get("PCOUNT", 0))
        gcount = int(hdr.get("GCOUNT", 1))
        zimage = bool(hdr.get("ZIMAGE", False))

        if bitpix == 0 or naxis < 0 or pcount < 0 or gcount < 0:
            raise APIError(
                status_code=400,
                code="INVALID_FITS_HEADER",
                message="Malformed FITS structural keywords (BITPIX/NAXIS/PCOUNT/GCOUNT).",
            )

        dims: list[int] = []
        for ax in range(1, naxis + 1):
            d = int(hdr.get(f"NAXIS{ax}", 0))
            if d < 0:
                raise APIError(
                    status_code=400,
                    code="INVALID_FITS_HEADER",
                    message=f"Negative NAXIS{ax} dimension in FITS header.",
                )
            dims.append(d)

        n_elems = math.prod(dims) if naxis > 0 else 0
        is_image_hdu = (hdu_idx == 0) or (xtension == "IMAGE")

        if zimage:
            saw_compressed = True

        # Exact FITS 4.0 byte length including heap PCOUNT & GCOUNT (preserves MEF alignment!)
        data_bytes = (abs(bitpix) // 8) * gcount * (pcount + n_elems)
        padded_bytes = ((data_bytes + FITS_BLOCK_BYTES - 1) // FITS_BLOCK_BYTES) * FITS_BLOCK_BYTES
        data_end = data_start + padded_bytes

        # Pre-allocation pixel-bomb check BEFORE reading or allocating image array
        if is_image_hdu and naxis > 0 and n_elems > MAX_PIXELS:
            raise APIError(
                status_code=413,
                code="IMAGE_BOMB_REJECTED",
                message=f"FITS image contains {n_elems:,} pixels, exceeding the {MAX_PIXELS:,} safety ceiling.",
                detail={"pixels": n_elems, "max_pixels": MAX_PIXELS},
            )

        if data_end > len(payload):
            raise APIError(
                status_code=400,
                code="TRUNCATED_FITS",
                message="FITS payload is shorter than declared HDU data block size.",
                detail={"expected_bytes": data_end, "received_bytes": len(payload)},
            )

        # Skip empty primary HDU (NAXIS=0) or non-IMAGE extensions (BINTABLE / ASCII TABLE)
        if not is_image_hdu or naxis == 0 or n_elems == 0:
            offset = data_end
            continue

        if naxis not in (2, 3):
            raise APIError(
                status_code=422,
                code="INVALID_FITS_SHAPE",
                message=f"Unsupported FITS image NAXIS={naxis}; expected 2D or 3D image HDU.",
                detail={"naxis": naxis, "dims": dims},
            )

        if bitpix not in _BITPIX_DTYPE:
            raise APIError(
                status_code=422,
                code="UNSUPPORTED_BITPIX",
                message=f"Unsupported FITS BITPIX={bitpix}; supported: 8, 16, 32, -32, -64.",
                detail={"bitpix": bitpix},
            )

        # Extract big-endian pixel buffer (ignoring trailing padding)
        raw_pixel_bytes = (abs(bitpix) // 8) * n_elems
        raw = np.frombuffer(
            payload,
            dtype=np.dtype(_BITPIX_DTYPE[bitpix]),
            count=n_elems,
            offset=data_start,
        )

        # Reshape per FITS Fortran-axis order: (NAXIS2, NAXIS1) or (NAXIS3, NAXIS2, NAXIS1)
        shape = (dims[1], dims[0]) if naxis == 2 else (dims[2], dims[1], dims[0])
        raw = raw.reshape(shape)

        # Mask integer BLANK values before scaling, apply BSCALE/BZERO strictly in float64
        blank_val = hdr.get("BLANK") if bitpix > 0 else None
        blank_mask = (raw == int(blank_val)) if (blank_val is not None and isinstance(blank_val, int)) else None

        bscale = float(hdr.get("BSCALE", 1.0))
        bzero = float(hdr.get("BZERO", 0.0))
        arr_f64 = raw.astype(np.float64)
        if bscale != 1.0:
            arr_f64 *= bscale
        if bzero != 0.0:
            arr_f64 += bzero
        if blank_mask is not None:
            arr_f64[blank_mask] = np.nan

        arr = arr_f64.astype(np.float32)
        warnings: list[str] = []

        if arr.ndim == 2:
            flux_grz = np.stack([arr, arr, arr], axis=0)
            warnings.append("Single-band 2D FITS replicated across (g, r, z) channels.")
            return FitsImageResult(
                flux_grz=flux_grz,
                input_format="fits_2d",
                original_shape=[int(arr.shape[0]), int(arr.shape[1])],
                warnings=warnings,
                header=hdr,
            )

        c_dim, h_dim, w_dim = arr.shape
        orig_shape = [int(c_dim), int(h_dim), int(w_dim)]
        if c_dim == 1:
            flux_grz = np.repeat(arr, 3, axis=0)
            warnings.append("Single-band 2D FITS replicated across (g, r, z) channels.")
            return FitsImageResult(
                flux_grz=flux_grz,
                input_format="fits_2d",
                original_shape=orig_shape,
                warnings=warnings,
                header=hdr,
            )
        if c_dim == 3:
            return FitsImageResult(
                flux_grz=np.ascontiguousarray(arr, dtype=np.float32),
                input_format="fits_3d",
                original_shape=orig_shape,
                warnings=warnings,
                header=hdr,
            )
        if c_dim == 4:
            idxs, warn_msg = _select_4band_grz_indices(hdr)
            warnings.append(warn_msg)
            return FitsImageResult(
                flux_grz=np.ascontiguousarray(arr[idxs], dtype=np.float32),
                input_format="fits_4d_sliced",
                original_shape=orig_shape,
                warnings=warnings,
                header=hdr,
            )

        raise APIError(
            status_code=422,
            code="INVALID_FITS_CHANNELS",
            message=f"Unsupported 3D FITS channel count NAXIS3={c_dim}; expected 1, 3, or 4 bands.",
            detail={"naxis3": int(c_dim), "original_shape": orig_shape},
        )

    if saw_compressed:
        raise APIError(
            status_code=422,
            code="COMPRESSED_FITS_UNSUPPORTED",
            message="Tile-compressed FITS (ZIMAGE=T) is not supported. Upload uncompressed FITS (.fits/.fits.gz) or PNG/JPEG/WebP.",
        )

    raise APIError(
        status_code=422,
        code="NO_IMAGE_HDU",
        message="No uncompressed 2D/3D IMAGE HDU was found in the uploaded FITS file.",
    )
