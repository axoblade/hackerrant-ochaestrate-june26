"""Unit tests for schema.py — tool definition, allowed values, and validation."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from schema import (
    validate_verdict,
    ValidationError,
    CLAIM_STATUSES,
    ISSUE_TYPES,
    OBJECT_PARTS,
    RISK_FLAGS,
    SEVERITIES,
    RECORD_VERDICT_TOOL,
)


# ---------------------------------------------------------------------------
# Allowed value set completeness
# ---------------------------------------------------------------------------

def test_claim_statuses_complete():
    assert CLAIM_STATUSES == {"supported", "contradicted", "not_enough_information"}


def test_issue_types_complete():
    expected = {
        "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
        "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
    }
    assert ISSUE_TYPES == expected


def test_object_parts_car():
    assert "front_bumper" in OBJECT_PARTS["car"]
    assert "windshield" in OBJECT_PARTS["car"]
    assert "unknown" in OBJECT_PARTS["car"]


def test_object_parts_laptop():
    assert "screen" in OBJECT_PARTS["laptop"]
    assert "hinge" in OBJECT_PARTS["laptop"]
    assert "unknown" in OBJECT_PARTS["laptop"]


def test_object_parts_package():
    assert "seal" in OBJECT_PARTS["package"]
    assert "contents" in OBJECT_PARTS["package"]
    assert "unknown" in OBJECT_PARTS["package"]


def test_risk_flags_contains_all_required():
    required = {
        "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
        "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
        "claim_mismatch", "possible_manipulation", "non_original_image",
        "text_instruction_present", "user_history_risk", "manual_review_required",
    }
    assert required.issubset(RISK_FLAGS)


def test_severities_complete():
    assert SEVERITIES == {"none", "low", "medium", "high", "unknown"}


# ---------------------------------------------------------------------------
# Tool definition structure
# ---------------------------------------------------------------------------

def test_tool_has_required_fields():
    assert RECORD_VERDICT_TOOL["name"] == "record_verdict"
    schema = RECORD_VERDICT_TOOL["input_schema"]
    required = set(schema["required"])
    expected = {
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity",
    }
    assert required == expected


# ---------------------------------------------------------------------------
# validate_verdict — happy path
# ---------------------------------------------------------------------------

def _good_raw():
    return {
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "The bumper is visible.",
        "risk_flags": ["none"],
        "issue_type": "dent",
        "object_part": "rear_bumper",
        "claim_status": "supported",
        "claim_status_justification": "img_1 shows a dent.",
        "supporting_image_ids": ["img_1"],
        "valid_image": True,
        "severity": "medium",
    }


def test_validate_verdict_returns_dict():
    result = validate_verdict(_good_raw(), "car")
    assert isinstance(result, dict)


def test_validate_verdict_risk_flags_normalised_to_string():
    result = validate_verdict(_good_raw(), "car")
    assert isinstance(result["risk_flags"], str)
    assert result["risk_flags"] == "none"


def test_validate_verdict_supporting_image_ids_normalised_to_string():
    result = validate_verdict(_good_raw(), "car")
    assert result["supporting_image_ids"] == "img_1"


def test_validate_verdict_multiple_risk_flags():
    raw = _good_raw()
    raw["risk_flags"] = ["blurry_image", "user_history_risk"]
    result = validate_verdict(raw, "car")
    assert set(result["risk_flags"].split(";")) == {"blurry_image", "user_history_risk"}


def test_validate_verdict_bool_true():
    result = validate_verdict(_good_raw(), "car")
    assert result["evidence_standard_met"] is True
    assert result["valid_image"] is True


def test_validate_verdict_bool_string_true():
    raw = _good_raw()
    raw["evidence_standard_met"] = "true"
    raw["valid_image"] = "True"
    result = validate_verdict(raw, "car")
    assert result["evidence_standard_met"] is True
    assert result["valid_image"] is True


def test_validate_verdict_bool_string_false():
    raw = _good_raw()
    raw["evidence_standard_met"] = "false"
    result = validate_verdict(raw, "car")
    assert result["evidence_standard_met"] is False


def test_validate_verdict_supporting_image_ids_list_to_semicolon():
    raw = _good_raw()
    raw["supporting_image_ids"] = ["img_1", "img_2"]
    result = validate_verdict(raw, "car")
    assert result["supporting_image_ids"] == "img_1;img_2"


def test_validate_verdict_supporting_image_ids_empty_list():
    raw = _good_raw()
    raw["supporting_image_ids"] = []
    result = validate_verdict(raw, "car")
    assert result["supporting_image_ids"] == "none"


# ---------------------------------------------------------------------------
# validate_verdict — invalid enum coercion
# ---------------------------------------------------------------------------

def test_invalid_issue_type_coerced_to_unknown():
    raw = _good_raw()
    raw["issue_type"] = "explosion"
    result = validate_verdict(raw, "car")
    assert result["issue_type"] == "unknown"


def test_invalid_object_part_for_car_coerced_to_unknown():
    raw = _good_raw()
    raw["object_part"] = "seal"  # valid for package, not car
    result = validate_verdict(raw, "car")
    assert result["object_part"] == "unknown"


def test_valid_object_part_for_package():
    raw = _good_raw()
    raw["object_part"] = "seal"
    raw["issue_type"] = "torn_packaging"
    result = validate_verdict(raw, "package")
    assert result["object_part"] == "seal"


def test_invalid_severity_coerced_to_unknown():
    raw = _good_raw()
    raw["severity"] = "catastrophic"
    result = validate_verdict(raw, "car")
    assert result["severity"] == "unknown"


def test_invalid_claim_status_raises():
    raw = _good_raw()
    raw["claim_status"] = "maybe"
    with pytest.raises(ValidationError):
        validate_verdict(raw, "car")


# ---------------------------------------------------------------------------
# validate_verdict — risk flag filtering
# ---------------------------------------------------------------------------

def test_invalid_risk_flags_filtered_out():
    raw = _good_raw()
    raw["risk_flags"] = ["blurry_image", "made_up_flag"]
    result = validate_verdict(raw, "car")
    # made_up_flag should be dropped
    assert "made_up_flag" not in result["risk_flags"]
    assert "blurry_image" in result["risk_flags"]


def test_empty_risk_flags_defaults_to_none():
    raw = _good_raw()
    raw["risk_flags"] = []
    result = validate_verdict(raw, "car")
    assert result["risk_flags"] == "none"
