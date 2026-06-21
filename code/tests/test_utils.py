"""Unit tests for utils.py — image loading, CSV helpers, retry logic."""

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from utils import (
    load_images_as_b64,
    load_csv_as_dicts,
    load_user_history,
    load_evidence_requirements,
    get_requirements_for_object,
    write_output_csv,
    _guess_media_type,
    _detect_media_type,
)


# ---------------------------------------------------------------------------
# _guess_media_type
# ---------------------------------------------------------------------------

def test_guess_jpeg():
    p = Path("photo.jpg")
    assert _guess_media_type(p) == "image/jpeg"


def test_guess_jpeg_uppercase():
    p = Path("photo.JPEG")
    assert _guess_media_type(p) == "image/jpeg"


def test_guess_png():
    p = Path("photo.png")
    assert _guess_media_type(p) == "image/png"


def test_guess_webp():
    p = Path("photo.webp")
    assert _guess_media_type(p) == "image/webp"


def test_guess_unknown_defaults_to_jpeg():
    # .xyz has no known MIME mapping so mimetypes.guess_type returns None → fallback to image/jpeg
    p = Path("photo.xyz")
    assert _guess_media_type(p) == "image/jpeg"


# ---------------------------------------------------------------------------
# _detect_media_type  (magic-bytes detection)
# ---------------------------------------------------------------------------

JPEG_HEADER = b"\xff\xd8\xff\xe0" + b"\x00" * 8
PNG_HEADER = b"\x89PNG\r\n\x1a\n" + b"\x00" * 4
WEBP_HEADER = b"RIFF\x00\x00\x00\x00WEBP"
GIF_HEADER = b"GIF89a" + b"\x00" * 6


def test_detect_jpeg_by_magic(tmp_path):
    p = tmp_path / "img.jpg"
    p.write_bytes(JPEG_HEADER)
    assert _detect_media_type(p) == "image/jpeg"


def test_detect_png_by_magic(tmp_path):
    p = tmp_path / "img.jpg"  # wrong extension on purpose
    p.write_bytes(PNG_HEADER)
    assert _detect_media_type(p) == "image/png"


def test_detect_webp_by_magic(tmp_path):
    p = tmp_path / "img.jpg"  # wrong extension — key test case
    p.write_bytes(WEBP_HEADER)
    assert _detect_media_type(p) == "image/webp"


def test_detect_gif_by_magic(tmp_path):
    p = tmp_path / "img.jpg"  # wrong extension
    p.write_bytes(GIF_HEADER)
    assert _detect_media_type(p) == "image/gif"


def test_detect_falls_back_to_extension(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"\x00" * 12)  # unrecognised header → falls back to extension
    assert _detect_media_type(p) == "image/png"


def test_load_images_detects_webp_with_jpg_extension(tmp_path):
    """Core regression: a .jpg file whose content is WebP must be sent as image/webp."""
    img_dir = tmp_path / "images" / "test" / "case_webp"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "img_1.jpg"
    img_file.write_bytes(WEBP_HEADER)

    result = load_images_as_b64("images/test/case_webp/img_1.jpg", tmp_path)

    assert len(result) == 1
    assert result[0]["media_type"] == "image/webp"


# ---------------------------------------------------------------------------
# load_images_as_b64
# ---------------------------------------------------------------------------

def test_load_images_returns_list(tmp_path):
    # Create a tiny fake JPEG (minimal valid bytes)
    img_dir = tmp_path / "images" / "test" / "case_001"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "img_1.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 10)  # minimal JPEG header

    paths_str = "images/test/case_001/img_1.jpg"
    result = load_images_as_b64(paths_str, tmp_path)

    assert len(result) == 1
    assert result[0]["id"] == "img_1"
    assert result[0]["media_type"] == "image/jpeg"
    assert isinstance(result[0]["data"], str)
    assert len(result[0]["data"]) > 0


def test_load_images_multiple(tmp_path):
    img_dir = tmp_path / "images" / "test" / "case_002"
    img_dir.mkdir(parents=True)
    for i in (1, 2):
        (img_dir / f"img_{i}.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 10)

    paths_str = "images/test/case_002/img_1.jpg;images/test/case_002/img_2.jpg"
    result = load_images_as_b64(paths_str, tmp_path)

    assert len(result) == 2
    ids = [r["id"] for r in result]
    assert "img_1" in ids
    assert "img_2" in ids


def test_load_images_missing_file_skipped(tmp_path):
    paths_str = "images/test/case_999/img_1.jpg"
    result = load_images_as_b64(paths_str, tmp_path)
    assert result == []


def test_load_images_empty_string(tmp_path):
    result = load_images_as_b64("", tmp_path)
    assert result == []


def test_load_images_semicolons_only(tmp_path):
    result = load_images_as_b64(";;;", tmp_path)
    assert result == []


# ---------------------------------------------------------------------------
# load_csv_as_dicts
# ---------------------------------------------------------------------------

def test_load_csv_as_dicts(tmp_path):
    csv_file = tmp_path / "test.csv"
    csv_file.write_text('"a","b"\n"1","2"\n"3","4"\n', encoding="utf-8")
    rows = load_csv_as_dicts(csv_file)
    assert len(rows) == 2
    assert rows[0] == {"a": "1", "b": "2"}
    assert rows[1] == {"a": "3", "b": "4"}


def test_load_csv_empty(tmp_path):
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text('"a","b"\n', encoding="utf-8")
    rows = load_csv_as_dicts(csv_file)
    assert rows == []


# ---------------------------------------------------------------------------
# load_user_history
# ---------------------------------------------------------------------------

def test_load_user_history_keyed_by_user_id(tmp_path):
    csv_file = tmp_path / "user_history.csv"
    csv_file.write_text(
        '"user_id","past_claim_count"\n"user_001","3"\n"user_002","1"\n',
        encoding="utf-8",
    )
    history = load_user_history(csv_file)
    assert "user_001" in history
    assert history["user_001"]["past_claim_count"] == "3"
    assert "user_002" in history


# ---------------------------------------------------------------------------
# get_requirements_for_object
# ---------------------------------------------------------------------------

def test_get_requirements_for_object_car():
    reqs = [
        {"requirement_id": "R1", "claim_object": "car", "applies_to": "dent", "minimum_image_evidence": "x"},
        {"requirement_id": "R2", "claim_object": "laptop", "applies_to": "crack", "minimum_image_evidence": "y"},
        {"requirement_id": "R3", "claim_object": "all", "applies_to": "general", "minimum_image_evidence": "z"},
    ]
    result = get_requirements_for_object(reqs, "car")
    ids = [r["requirement_id"] for r in result]
    assert "R1" in ids
    assert "R3" in ids
    assert "R2" not in ids


def test_get_requirements_for_object_all_included():
    reqs = [
        {"requirement_id": "R1", "claim_object": "all", "applies_to": "general", "minimum_image_evidence": "x"},
    ]
    for obj in ("car", "laptop", "package"):
        result = get_requirements_for_object(reqs, obj)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# write_output_csv
# ---------------------------------------------------------------------------

def test_write_output_csv_columns(tmp_path):
    output_path = tmp_path / "output.csv"
    rows = [{
        "user_id": "user_001",
        "image_paths": "images/test/case_001/img_1.jpg",
        "user_claim": "A dent on the bumper.",
        "claim_object": "car",
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Visible.",
        "risk_flags": "none",
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status": "supported",
        "claim_status_justification": "Image shows dent.",
        "supporting_image_ids": "img_1",
        "valid_image": True,
        "severity": "medium",
    }]
    write_output_csv(rows, output_path)

    with open(output_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        out_rows = list(reader)

    assert len(out_rows) == 1
    assert out_rows[0]["user_id"] == "user_001"
    assert out_rows[0]["claim_status"] == "supported"
    assert out_rows[0]["severity"] == "medium"


def test_write_output_csv_column_order(tmp_path):
    output_path = tmp_path / "output.csv"
    rows = [{
        "user_id": "u1", "image_paths": "p", "user_claim": "c", "claim_object": "car",
        "evidence_standard_met": True, "evidence_standard_met_reason": "r",
        "risk_flags": "none", "issue_type": "dent", "object_part": "door",
        "claim_status": "supported", "claim_status_justification": "j",
        "supporting_image_ids": "img_1", "valid_image": True, "severity": "low",
    }]
    write_output_csv(rows, output_path)

    with open(output_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)

    expected_order = [
        "user_id", "image_paths", "user_claim", "claim_object",
        "evidence_standard_met", "evidence_standard_met_reason",
        "risk_flags", "issue_type", "object_part", "claim_status",
        "claim_status_justification", "supporting_image_ids",
        "valid_image", "severity",
    ]
    assert headers == expected_order
