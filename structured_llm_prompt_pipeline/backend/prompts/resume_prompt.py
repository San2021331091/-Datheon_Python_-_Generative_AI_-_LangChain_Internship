"""Parameterized prompt template and few-shot examples for resume analysis."""

from __future__ import annotations

from prompts.base_prompt import BasePromptTemplate, FewShotExample
from schemas.resume_schema import ResumeAnalysis

RESUME_FEW_SHOT_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        name="experienced_candidate_resume",
        document_text=(
            "Elena Vance\n"
            "elena.vance@techmail.org | +1 (415) 555-0192 | San Francisco, CA\n\n"
            "SUMMARY\n"
            "Senior Backend Engineer with 5.5 years of experience building scalable APIs and ML pipelines.\n\n"
            "EXPERIENCE\n"
            "Senior Software Engineer — FinScale Inc. (San Francisco, CA) | 2023-03 - Present\n"
            "- Architected FastAPI microservices serving 10M daily requests.\n"
            "- Built Pydantic validation pipelines for LLM document extraction.\n"
            "Software Engineer — CloudPulse | 2021-06 - 2023-02\n"
            "- Developed PostgreSQL data ingestion workflows in Python.\n\n"
            "EDUCATION\n"
            "M.S. in Computer Science, University of California, Berkeley (2021)\n\n"
            "TECHNICAL SKILLS\n"
            "Python, FastAPI, Pydantic, PostgreSQL, Docker\n"
            "SOFT SKILLS\n"
            "Technical Mentorship, Cross-functional Communication\n"
            "CERTIFICATIONS\n"
            "AWS Certified Solutions Architect - Associate (Amazon Web Services, 2024)\n"
            "PROJECTS\n"
            "OpenInvoiceParser: Open-source structured LLM invoice extractor using Python and OpenAI.\n"
            "LANGUAGES\n"
            "English, Spanish"
        ),
        expected_output={
            "document_type": "resume",
            "candidate_name": "Elena Vance",
            "email": "elena.vance@techmail.org",
            "phone": "+1 (415) 555-0192",
            "location": "San Francisco, CA",
            "professional_summary": "Senior Backend Engineer with 5.5 years of experience building scalable APIs and ML pipelines.",
            "education": [
                {
                    "degree": "M.S. in Computer Science",
                    "institution": "University of California, Berkeley",
                    "field_of_study": "Computer Science",
                    "graduation_year": 2021,
                    "gpa": None,
                }
            ],
            "work_experience": [
                {
                    "job_title": "Senior Software Engineer",
                    "company": "FinScale Inc.",
                    "location": "San Francisco, CA",
                    "start_date": "2023-03",
                    "end_date": "Present",
                    "responsibilities": [
                        "Architected FastAPI microservices serving 10M daily requests.",
                        "Built Pydantic validation pipelines for LLM document extraction.",
                    ],
                },
                {
                    "job_title": "Software Engineer",
                    "company": "CloudPulse",
                    "location": None,
                    "start_date": "2021-06",
                    "end_date": "2023-02",
                    "responsibilities": [
                        "Developed PostgreSQL data ingestion workflows in Python.",
                    ],
                },
            ],
            "technical_skills": ["Python", "FastAPI", "Pydantic", "PostgreSQL", "Docker"],
            "soft_skills": ["Technical Mentorship", "Cross-functional Communication"],
            "certifications": [
                {
                    "name": "AWS Certified Solutions Architect - Associate",
                    "issuer": "Amazon Web Services",
                    "year": 2024,
                }
            ],
            "projects": [
                {
                    "name": "OpenInvoiceParser",
                    "description": "Open-source structured LLM invoice extractor.",
                    "technologies": ["Python", "OpenAI"],
                    "url": None,
                }
            ],
            "languages": ["English", "Spanish"],
            "years_of_experience": 5.5,
        },
    ),
    FewShotExample(
        name="entry_level_graduate_resume",
        document_text=(
            "John Smith\n"
            "Email: john@example.com | Phone: +880123456789 | Dhaka, Bangladesh\n"
            "Objective: Python developer with experience in AI applications.\n"
            "Education: BSc in Computer Science, ABC University, Graduated 2025\n"
            "Skills: Python, Machine Learning, API Integration, Pydantic"
        ),
        expected_output={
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
                    "field_of_study": "Computer Science",
                    "graduation_year": 2025,
                    "gpa": None,
                }
            ],
            "work_experience": [],
            "technical_skills": ["Python", "Machine Learning", "API Integration", "Pydantic"],
            "soft_skills": [],
            "certifications": [],
            "projects": [],
            "languages": [],
            "years_of_experience": None,
        },
    ),
)

RESUME_PROMPT_TEMPLATE = BasePromptTemplate(
    document_type="resume",
    system_role=(
        "You are an expert talent acquisition and HR document parser specialized in "
        "extracting structured candidate profiles from resumes and CVs."
    ),
    schema_model=ResumeAnalysis,
    extraction_rules=(
        "Extract valid RFC email addresses into email, or null if none is present.",
        "Preserve phone number formatting with digits and optional + country prefix, or null if absent.",
        "Separate hard/technical competencies into technical_skills and interpersonal/leadership competencies into soft_skills.",
        "Extract academic qualifications chronologically into education with integer graduation_year when known.",
        "Extract professional roles into work_experience with clear job_title, company, dates, and bullet responsibilities.",
        "Extract certifications and projects as structured objects; return [] when none are mentioned.",
        "Set years_of_experience as a numeric float ONLY when explicitly stated or cleanly determinable from employment dates; otherwise null.",
    ),
    few_shot_examples=RESUME_FEW_SHOT_EXAMPLES,
)
