"""
utils.py — Image loading, CSV helpers, retry logic.
"""

from __future__ import annotations

import base64
import csv
import mimetypes
import os
import random
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

# Formats accepted by Anthropic's vision API
_ANTHROPIC_SUPPORTED = {"image/jpeg", "image/png", "image/webp", "image/gif"}


def load_images_as_b64(image_paths_str: str, dataset_root: str | Path) -> list[dict]:
    """
    Parse a semicolon-separated image_paths string, load each image from disk,
    and return a list of base64-encoded dicts ready for Claude's vision API.

    Each dict: {"id": "img_1", "media_type": "image/jpeg", "data": "<base64>"}

    Skips images that cannot be found and logs a warning.
    Images in unsupported formats (AVIF, HEIC) are converted to JPEG via Pillow;
    if Pillow is not available the image is skipped with a warning.
    """
    dataset_root = Path(dataset_root)
    result = []

    if not image_paths_str or not image_paths_str.strip():
        return result

    for raw_path in image_paths_str.split(";"):
        raw_path = raw_path.strip()
        if not raw_path:
            continue

        full_path = dataset_root / raw_path
        if not full_path.exists():
            print(f"[WARN] Image not found: {full_path}")
            continue

        image_id = full_path.stem  # filename without extension, e.g. "img_1"
        media_type = _detect_media_type(full_path)

        if media_type not in _ANTHROPIC_SUPPORTED:
            print(f"[WARN] {full_path.name}: unsupported format {media_type!r}, converting to JPEG...")
            converted = _convert_to_jpeg_b64(full_path)
            if converted is None:
                print(f"[WARN] Skipping {full_path.name} (conversion failed — install Pillow).")
                continue
            media_type, data = converted
        else:
            with open(full_path, "rb") as f:
                data = base64.standard_b64encode(f.read()).decode("ascii")

        result.append({"id": image_id, "media_type": media_type, "data": data})

    return result


def _convert_to_jpeg_b64(path: Path) -> tuple[str, str] | None:
    """Convert an unsupported image (e.g. AVIF, HEIC) to JPEG using Pillow.

    Returns (media_type, base64_data) on success, None if conversion fails.
    """
    try:
        import io
        from PIL import Image
        with Image.open(path) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            data = base64.standard_b64encode(buf.getvalue()).decode("ascii")
        return "image/jpeg", data
    except ImportError:
        print(f"[WARN] Pillow not installed — cannot convert {path.name}. Run: pip install Pillow")
        return None
    except Exception as e:
        print(f"[WARN] Pillow conversion failed for {path.name}: {e}")
        return None


def _detect_media_type(path: Path) -> str:
    """
    Detect actual image format by reading magic bytes from the file header.
    Falls back to extension-based guessing when the header is unrecognised.
    This handles the common case where images are saved with the wrong extension
    (e.g. a WebP or AVIF file named img_1.jpg).
    """
    try:
        with open(path, "rb") as f:
            header = f.read(12)
    except (IOError, OSError):
        return _guess_media_type(path)

    # JPEG: FF D8 FF
    if header[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    # PNG: 89 50 4E 47 0D 0A 1A 0A
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    # WebP: RIFF????WEBP
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    # GIF: GIF87a or GIF89a
    if header[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    # AVIF / HEIC / HEIF: ISO Base Media File (ftyp box at offset 4)
    # Structure: [4-byte box size][ftyp][4-byte brand]
    # Common brands: avif, avis (AVIF), heic, heix, mif1, msf1 (HEIC/HEIF)
    if header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand[:3] in (b"avi", b"hei", b"mif", b"msf"):
            brand_str = brand.rstrip(b"\x00").decode("ascii", errors="replace")
            return f"image/{brand_str}"

    return _guess_media_type(path)


def _guess_media_type(path: Path) -> str:
    """Guess media type from file extension. Used as fallback by _detect_media_type."""
    mime, _ = mimetypes.guess_type(str(path))
    if mime and mime.startswith("image/"):
        return mime
    ext = path.suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(ext, "image/jpeg")


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def load_csv_as_dicts(path: str | Path) -> list[dict]:
    """Load a CSV file and return a list of row dicts."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def load_user_history(path: str | Path) -> dict[str, dict]:
    """Load user_history.csv and return a dict keyed by user_id."""
    rows = load_csv_as_dicts(path)
    return {row["user_id"]: row for row in rows}


def load_evidence_requirements(path: str | Path) -> list[dict]:
    """Load evidence_requirements.csv and return list of requirement dicts."""
    return load_csv_as_dicts(path)


def get_requirements_for_object(
    requirements: list[dict], claim_object: str
) -> list[dict]:
    """
    Filter requirements to those relevant to the given claim_object.
    Includes rows where claim_object matches or is 'all'.
    """
    return [
        r for r in requirements
        if r.get("claim_object") in (claim_object, "all")
    ]


def write_output_csv(rows: list[dict], output_path: str | Path) -> None:
    """Write a list of output row dicts to output.csv in the required column order."""
    output_path = Path(output_path)
    columns = [
        "user_id",
        "image_paths",
        "user_claim",
        "claim_object",
        "evidence_standard_met",
        "evidence_standard_met_reason",
        "risk_flags",
        "issue_type",
        "object_part",
        "claim_status",
        "claim_status_justification",
        "supporting_image_ids",
        "valid_image",
        "severity",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------

def retry_with_backoff(fn, max_retries: int = 5, base_delay: float = 3.0):
    """
    Call fn() with exponential backoff + jitter on transient errors.
    Retries on anthropic.RateLimitError and anthropic.APIStatusError with 529.
    Jitter spreads concurrent retries so workers don't all wake simultaneously.
    """
    import anthropic  # local import to keep utils testable without anthropic installed

    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except anthropic.RateLimitError as e:
            last_exc = e
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt) + random.uniform(0, base_delay)
                print(f"[RETRY] Rate limit hit, waiting {delay:.1f}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(delay)
        except anthropic.APIStatusError as e:
            if e.status_code == 529 and attempt < max_retries:
                last_exc = e
                delay = base_delay * (2 ** attempt) + random.uniform(0, base_delay)
                print(f"[RETRY] API overloaded (529), waiting {delay:.1f}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(delay)
            else:
                raise
    raise last_exc
