"""Strict Pydantic schemas for resume/CV document extraction."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

PHONE_PATTERN = re.compile(r"^[+\d][\d\s().\-]{5,24}$")


def _clean_string_list(values: object) -> object:
    """Trim and remove empty entries while preserving list order."""
    if not isinstance(values, list):
        return values
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            cleaned.append(item)
            continue
        text = item.strip()
        if not text:
            continue
        key = text.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


class EducationEntry(BaseModel):
    """Academic qualification entry from a resume."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    degree: str = Field(
        ...,
        min_length=1,
        description="Degree or qualification name (e.g. BSc in Computer Science).",
    )
    institution: str = Field(
        ...,
        min_length=1,
        description="University, college, or issuing educational institution.",
    )
    field_of_study: Optional[str] = Field(
        default=None,
        description="Major or specialization, if separate from degree.",
    )
    graduation_year: Optional[int] = Field(
        default=None,
        ge=1950,
        le=2035,
        description="Four-digit graduation or expected completion year.",
    )
    gpa: Optional[str] = Field(
        default=None,
        description="Grade point average or classification if mentioned.",
    )


class WorkExperienceEntry(BaseModel):
    """Professional work experience entry from a resume."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    job_title: str = Field(
        ...,
        min_length=1,
        description="Role or job title held.",
    )
    company: str = Field(
        ...,
        min_length=1,
        description="Employer or organization name.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Role location (city, country, or Remote).",
    )
    start_date: Optional[str] = Field(
        default=None,
        description="Start date (e.g. YYYY-MM or YYYY).",
    )
    end_date: Optional[str] = Field(
        default=None,
        description="End date (e.g. YYYY-MM, YYYY, or Present).",
    )
    responsibilities: list[str] = Field(
        default_factory=list,
        description="Key responsibilities and achievements.",
    )

    @field_validator("responsibilities", mode="before")
    @classmethod
    def clean_responsibilities(cls, value: object) -> object:
        """Remove empty bullets while keeping order."""
        return _clean_string_list(value)


class CertificationEntry(BaseModel):
    """Professional certification or license entry."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(
        ...,
        min_length=1,
        description="Certification title.",
    )
    issuer: Optional[str] = Field(
        default=None,
        description="Certifying organization or vendor.",
    )
    year: Optional[int] = Field(
        default=None,
        ge=1950,
        le=2035,
        description="Year earned or issued.",
    )


class ProjectEntry(BaseModel):
    """Portfolio, academic, or open-source project entry."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(
        ...,
        min_length=1,
        description="Project name.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Concise summary of what was built or achieved.",
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies, frameworks, or tools used.",
    )
    url: Optional[str] = Field(
        default=None,
        description="Project repository or demo URL if mentioned.",
    )

    @field_validator("technologies", mode="before")
    @classmethod
    def clean_technologies(cls, value: object) -> object:
        """Deduplicate and clean technology tags."""
        return _clean_string_list(value)


class ResumeAnalysis(BaseModel):
    """Validated structured representation of an analyzed resume."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_type: Literal["resume"] = Field(
        default="resume",
        description="Fixed document type identifier.",
    )
    candidate_name: Optional[str] = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Full name of the candidate.",
    )
    email: Optional[EmailStr] = Field(
        ...,
        description="Primary candidate email address.",
    )
    phone: Optional[str] = Field(
        ...,
        description="Primary phone number.",
    )
    location: Optional[str] = Field(
        ...,
        description="Candidate city, state, or country.",
    )
    professional_summary: Optional[str] = Field(
        ...,
        description="Candidate profile or professional summary.",
    )
    education: list[EducationEntry] = Field(
        ...,
        description="List of educational qualifications.",
    )
    work_experience: list[WorkExperienceEntry] = Field(
        ...,
        description="List of work experience entries.",
    )
    technical_skills: list[str] = Field(
        ...,
        description="Technical skills, programming languages, frameworks, and tools.",
    )
    soft_skills: list[str] = Field(
        default_factory=list,
        description="Interpersonal, leadership, or communication skills.",
    )
    certifications: list[CertificationEntry] = Field(
        default_factory=list,
        description="Professional certifications and licenses.",
    )
    projects: list[ProjectEntry] = Field(
        default_factory=list,
        description="Notable projects mentioned in the resume.",
    )
    languages: list[str] = Field(
        default_factory=list,
        description="Spoken or written human languages.",
    )
    years_of_experience: Optional[float] = Field(
        default=None,
        ge=0,
        le=70,
        description="Total years of professional experience when determinable.",
    )

    @field_validator("email", mode="before")
    @classmethod
    def normalize_empty_email(cls, value: object) -> object:
        """Treat empty string as None so optional email validation passes."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: Optional[str]) -> Optional[str]:
        """Validate phone formatting and digit count when provided."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not PHONE_PATTERN.match(cleaned):
            raise ValueError(
                f"Invalid phone format '{value}'. Expected digits with optional +, spaces, hyphens, or parentheses."
            )
        digit_count = sum(ch.isdigit() for ch in cleaned)
        if digit_count < 7 or digit_count > 15:
            raise ValueError(
                f"Invalid phone number '{value}': expected between 7 and 15 digits."
            )
        return cleaned

    @field_validator("technical_skills", "soft_skills", "languages", mode="before")
    @classmethod
    def clean_skill_lists(cls, value: object) -> object:
        """Trim and deduplicate skill and language arrays."""
        return _clean_string_list(value)
