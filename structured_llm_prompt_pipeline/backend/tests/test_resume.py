"""Tests for resume Pydantic schemas, field constraints, and prompt templates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompts.resume_prompt import RESUME_PROMPT_TEMPLATE
from schemas.resume_schema import ResumeAnalysis
from utils.validator import SchemaValidationError, to_strict_json_schema, validate_payload

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_expected_resume_example_validates() -> None:
    payload = json.loads((EXAMPLES_DIR / "expected_resume_output.json").read_text(encoding="utf-8"))
    validated = validate_payload(payload, ResumeAnalysis)
    assert validated.candidate_name == "Marcus Chen"
    assert validated.email == "marcus.chen@devmail.io"
    assert len(validated.work_experience) == 2
    assert len(validated.certifications) == 2
    assert len(validated.projects) == 2
    assert validated.years_of_experience == 7.0


def test_resume_deduplicates_skills_and_handles_missing_optional_fields() -> None:
    payload = {
        "document_type": "resume",
        "candidate_name": "John Smith",
        "email": "john@example.com",
        "phone": "+880123456789",
        "location": "Dhaka, Bangladesh",
        "professional_summary": "Python developer with experience in AI applications.",
        "education": [
            {
                "degree": "BSc in Computer Science",
                "institution": "ABC University",
                "graduation_year": 2025,
            }
        ],
        "work_experience": [],
        "technical_skills": ["Python", " python ", "", "Pydantic"],
        "soft_skills": [],
        "certifications": [],
        "projects": [],
        "languages": ["English", "english"],
        "years_of_experience": None,
    }
    validated = validate_payload(payload, ResumeAnalysis)
    assert validated.technical_skills == ["Python", "Pydantic"]
    assert validated.languages == ["English"]
    assert validated.years_of_experience is None


def test_resume_rejects_invalid_email_phone_and_extra_fields() -> None:
    bad_payload = {
        "document_type": "resume",
        "candidate_name": "Jane Doe",
        "email": "not-an-email",
        "phone": "123",  # too short
        "location": None,
        "professional_summary": None,
        "education": [
            {
                "degree": "BSc",
                "institution": "State University",
                "graduation_year": 1800,  # out of bounds
            }
        ],
        "work_experience": [],
        "technical_skills": ["Python"],
        "years_of_experience": 120,  # out of bounds
        "rogue_field": True,
    }
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_payload(bad_payload, ResumeAnalysis)

    joined = "\n".join(exc_info.value.errors)
    assert "email" in joined
    assert "phone" in joined
    assert "education[0].graduation_year" in joined
    assert "years_of_experience" in joined
    assert "rogue_field" in joined


def test_resume_strict_json_schema_has_all_required_fields() -> None:
    schema = to_strict_json_schema(ResumeAnalysis)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())


def test_resume_prompt_template_renders_custom_instructions() -> None:
    messages = RESUME_PROMPT_TEMPLATE.render_messages(
        "Jane Doe - Python Engineer",
        extraction_fields=["candidate_name", "email", "technical_skills"],
        custom_instructions="Focus heavily on backend frameworks.",
        include_few_shot=True,
    )
    assert "candidate_name, email, technical_skills" in messages[0]["content"]
    assert "Focus heavily on backend frameworks." in messages[0]["content"]
    assert "<document>" in messages[-1]["content"]
