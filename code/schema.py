"""
schema.py — Claude tool definition and output validation for claim verdicts.

Defines the `record_verdict` tool that forces Claude to return structured output
matching the 14 required output columns exactly. Also provides a validator that
checks enum values and normalises the result to a clean dict.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Allowed values (verbatim from problem_statement.md)
# ---------------------------------------------------------------------------

CLAIM_STATUSES = {"supported", "contradicted", "not_enough_information"}

ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
}

OBJECT_PARTS: dict[str, set[str]] = {
    "car": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
        "headlight", "taillight", "fender", "quarter_panel", "body", "unknown",
    },
    "laptop": {
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port",
        "base", "body", "unknown",
    },
    "package": {
        "box", "package_corner", "package_side", "seal", "label", "contents",
        "item", "unknown",
    },
}

RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
}

SEVERITIES = {"none", "low", "medium", "high", "unknown"}

# ---------------------------------------------------------------------------
# Claude tool definition
# ---------------------------------------------------------------------------

RECORD_VERDICT_TOOL = {
    "name": "record_verdict",
    "description": (
        "Record the structured verdict for a damage claim. "
        "You MUST call this tool once with your complete assessment. "
        "All fields are required. Use only the allowed values listed in each field description."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "evidence_standard_met": {
                "type": "boolean",
                "description": (
                    "true if the submitted image set is sufficient to evaluate the claim; "
                    "false if images are missing, wrong, or too low quality to assess the claimed damage."
                ),
            },
            "evidence_standard_met_reason": {
                "type": "string",
                "description": "Short reason (1–2 sentences) explaining the evidence decision.",
            },
            "risk_flags": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "List of risk flags. Use ['none'] if no risks apply. "
                    "Allowed values: none, blurry_image, cropped_or_obstructed, low_light_or_glare, "
                    "wrong_angle, wrong_object, wrong_object_part, damage_not_visible, claim_mismatch, "
                    "possible_manipulation, non_original_image, text_instruction_present, "
                    "user_history_risk, manual_review_required."
                ),
            },
            "issue_type": {
                "type": "string",
                "description": (
                    "Visible issue type. Allowed: dent, scratch, crack, glass_shatter, broken_part, "
                    "missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown."
                ),
            },
            "object_part": {
                "type": "string",
                "description": (
                    "Relevant object part. "
                    "Car: front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, "
                    "taillight, fender, quarter_panel, body, unknown. "
                    "Laptop: screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown. "
                    "Package: box, package_corner, package_side, seal, label, contents, item, unknown."
                ),
            },
            "claim_status": {
                "type": "string",
                "enum": ["supported", "contradicted", "not_enough_information"],
                "description": "Final decision based on visual evidence.",
            },
            "claim_status_justification": {
                "type": "string",
                "description": (
                    "Concise image-grounded explanation. Mention relevant image IDs (e.g. img_1) when helpful."
                ),
            },
            "supporting_image_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Image IDs (filename without extension) that support the decision. "
                    "Use ['none'] if no image is sufficient."
                ),
            },
            "valid_image": {
                "type": "boolean",
                "description": (
                    "true if the image set is usable for automated review; "
                    "false if images are unreadable, too manipulated, or completely irrelevant."
                ),
            },
            "severity": {
                "type": "string",
                "enum": ["none", "low", "medium", "high", "unknown"],
                "description": "Estimated damage severity based on visual evidence.",
            },
        },
        "required": [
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
        ],
    },
}


# ---------------------------------------------------------------------------
# OpenAI-compatible tool definition (for DeepSeek in Strategy B)
# DeepSeek uses the OpenAI function-calling format: tools=[{"type":"function","function":{...}}]
# "parameters" replaces "input_schema"; top-level "name"/"description" move inside "function".
# ---------------------------------------------------------------------------

def _build_openai_properties() -> dict:
    """Derive OpenAI parameter properties from the Anthropic schema — single source of truth."""
    return RECORD_VERDICT_TOOL["input_schema"]["properties"]


RECORD_VERDICT_TOOL_OPENAI = {
    "type": "function",
    "function": {
        "name": "record_verdict",
        "description": RECORD_VERDICT_TOOL["description"],
        "parameters": {
            "type": "object",
            "properties": RECORD_VERDICT_TOOL["input_schema"]["properties"],
            "required": RECORD_VERDICT_TOOL["input_schema"]["required"],
        },
    },
}


# ---------------------------------------------------------------------------
# Output validation and normalisation
# ---------------------------------------------------------------------------

class ValidationError(ValueError):
    pass


def validate_verdict(raw: dict, claim_object: str) -> dict:
    """
    Validate and normalise a raw tool-use input dict returned by Claude.
    Returns a clean dict ready to write as a CSV row.
    Raises ValidationError if critical fields have invalid values.
    """
    result = dict(raw)

    # claim_status
    cs = result.get("claim_status", "")
    if cs not in CLAIM_STATUSES:
        raise ValidationError(f"Invalid claim_status: {cs!r}")

    # issue_type
    it = result.get("issue_type", "")
    if it not in ISSUE_TYPES:
        result["issue_type"] = "unknown"

    # object_part
    allowed_parts = OBJECT_PARTS.get(claim_object, set())
    op = result.get("object_part", "")
    if op not in allowed_parts:
        result["object_part"] = "unknown"

    # severity
    sev = result.get("severity", "")
    if sev not in SEVERITIES:
        result["severity"] = "unknown"

    # risk_flags — normalise to semicolon-separated string
    flags = result.get("risk_flags", [])
    if isinstance(flags, list):
        valid_flags = [f for f in flags if f in RISK_FLAGS]
        if not valid_flags:
            valid_flags = ["none"]
        result["risk_flags"] = ";".join(valid_flags)
    elif isinstance(flags, str):
        result["risk_flags"] = flags or "none"

    # supporting_image_ids — normalise to semicolon-separated string
    sids = result.get("supporting_image_ids", [])
    if isinstance(sids, list):
        result["supporting_image_ids"] = ";".join(sids) if sids else "none"
    elif isinstance(sids, str):
        result["supporting_image_ids"] = sids or "none"

    # booleans
    for bool_field in ("evidence_standard_met", "valid_image"):
        val = result.get(bool_field)
        if isinstance(val, str):
            result[bool_field] = val.lower() in ("true", "1", "yes")
        else:
            result[bool_field] = bool(val)

    return result
