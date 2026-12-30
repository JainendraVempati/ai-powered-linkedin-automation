"""Per-user resume upload, text extraction, and LangChain + OpenRouter parsing service."""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESUMES_DIR = PROJECT_ROOT / "data" / "resumes"
MAX_RESUME_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = frozenset({".pdf", ".doc", ".docx"})
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
OPENROUTER_TIMEOUT_MS = 90_000
OPENROUTER_MAX_ATTEMPTS = 3

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._\-]+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)


class ResumeConfigError(RuntimeError):
    """Raised when OpenRouter API key or langchain-openrouter package is not configured."""


def _coerce_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _coerce_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _coerce_str_list(value: Any) -> list[str]:
    if not value:
        return []
    raw_items = value if isinstance(value, list) else [value]
    result: list[str] = []
    for item in raw_items:
        if item is None:
            continue
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                result.append(cleaned)
        elif isinstance(item, (int, float, bool)):
            result.append(str(item))
        elif isinstance(item, dict):
            label = item.get("name") or item.get("title") or item.get("value") or item.get("url")
            if label and str(label).strip():
                result.append(str(label).strip())
    return result


class ExperienceItem(BaseModel):
    role: str = ""
    company: str = ""
    duration: str = ""
    location: str = ""
    highlights: list[str] = Field(default_factory=list)

    @field_validator("role", "company", "duration", "location", mode="before")
    @classmethod
    def _coerce_text_fields(cls, v: Any) -> str:
        return _coerce_str(v)

    @field_validator("highlights", mode="before")
    @classmethod
    def _coerce_highlights(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class EducationItem(BaseModel):
    degree: str = ""
    institution: str = ""
    year: str = ""
    details: str = ""

    @field_validator("degree", "institution", "year", "details", mode="before")
    @classmethod
    def _coerce_text_fields(cls, v: Any) -> str:
        return _coerce_str(v)


class ProjectItem(BaseModel):
    name: str = ""
    description: str = ""
    technologies: list[str] = Field(default_factory=list)
    url: str = ""

    @field_validator("name", "description", "url", mode="before")
    @classmethod
    def _coerce_text_fields(cls, v: Any) -> str:
        return _coerce_str(v)

    @field_validator("technologies", mode="before")
    @classmethod
    def _coerce_technologies(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class ResumeExtractionSchema(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    linkedin_url: str | None = None
    location: str | None = None
    summary: str | None = None
    current_job_title: str | None = None
    previous_job_titles: list[str] = Field(default_factory=list)
    primary_domain: str | None = None
    secondary_domains: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    programming_languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    cloud_platforms: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    total_experience_years: float | None = None
    relevant_experience_years: float | None = None
    seniority_level: str | None = None
    current_employer: str | None = None
    relocation_preference: str | None = None
    availability: str | None = None
    employer_email: str | None = None
    employer_phone: str | None = None
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    key_achievements: list[str] = Field(default_factory=list)
    industry_experience: list[str] = Field(default_factory=list)
    core_competencies: list[str] = Field(default_factory=list)
    skill_experience: list[dict[str, Any]] = Field(default_factory=list)
    work_authorization: str | None = None
    experience_calculation_uncertain: bool = False
    experience_uncertainty_notes: list[str] = Field(default_factory=list)

    @field_validator(
        "full_name", "email", "phone", "linkedin_url", "location", "summary",
        "current_job_title", "primary_domain", "seniority_level", "current_employer",
        "relocation_preference", "availability", "employer_email", "employer_phone",
        "work_authorization",
        mode="before",
    )
    @classmethod
    def _coerce_opt_text(cls, v: Any) -> str | None:
        return _coerce_optional_str(v)

    @field_validator("total_experience_years", "relevant_experience_years", mode="before")
    @classmethod
    def _coerce_experience_years(cls, v: Any) -> float | None:
        if v is None or v == "":
            return None
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return float(v)
        m = re.search(r"\d+(?:\.\d+)?", str(v))
        return float(m.group(0)) if m else None

    @field_validator(
        "skills", "previous_job_titles", "secondary_domains",
        "programming_languages", "frameworks", "cloud_platforms", "databases", "tools",
        "certifications", "languages", "links", "preferred_roles",
        "key_achievements", "industry_experience", "core_competencies",
        "experience_uncertainty_notes",
        mode="before",
    )
    @classmethod
    def _coerce_string_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)

    @field_validator("experience", "education", "projects", "skill_experience", mode="before")
    @classmethod
    def _coerce_object_lists(cls, v: Any) -> list[Any]:
        if not v:
            return []
        if isinstance(v, dict):
            return [v]
        if isinstance(v, list):
            return [x for x in v if isinstance(x, dict)]
        return []


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "resume.pdf").name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned[:120] or "resume.pdf"


def extract_resume_text(filename: str, data_bytes: bytes) -> str:
    """Extract plain text from a PDF or DOCX resume file."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data_bytes))
        pages: list[str] = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(txt.strip())
        return "\n\n".join(pages).strip()

    if ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(data_bytes))
        parts: list[str] = []
        for p in doc.paragraphs:
            if p.text and p.text.strip():
                parts.append(p.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts).strip()

    if ext == ".doc":
        # Legacy binary .doc fallback: extract printable ASCII/UTF-8 runs
        decoded = data_bytes.decode("latin-1", errors="ignore")
        runs = re.findall(r"[A-Za-z0-9@.,:;!?/()\-+#'\" ]{4,}", decoded)
        return re.sub(r"\s+", " ", " ".join(runs)).strip()[:50000]

    raise ValueError(f"Unsupported resume file type '{ext}'. Upload a PDF, DOC, or DOCX file.")


def _strip_json_fences(raw: str) -> str:
    text = _THINK_BLOCK_RE.sub("", raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in (None, "text") and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw)
    if not cleaned:
        raise ValueError("OpenRouter returned an empty response.")

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            candidate, _ = decoder.raw_decode(cleaned, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate

    raise ValueError("OpenRouter response did not contain a valid JSON object.")


def _is_non_retryable_openrouter_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in {401, 402, 403}:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "invalid api key",
            "unauthorized",
            "authentication",
            "user not found",
            "insufficient credits",
            "no cookie auth credentials",
            "error code: 401",
            "status code 401",
            "error code: 403",
            "status code 403",
        )
    )


def parse_resume_with_openrouter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse resume text into structured JSON using LangChain + OpenRouter (supports openrouter/free)."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL

    if not api_key:
        raise ResumeConfigError(
            "OPENROUTER_API_KEY is blank. Add your OpenRouter API key in .env and click 'Re-parse with AI'."
        )

    try:
        from langchain_openrouter import ChatOpenRouter
    except ImportError as exc:
        raise ResumeConfigError(
            "Package 'langchain-openrouter' is not installed. Run: pip install langchain-openrouter"
        ) from exc

    from langchain_core.prompts import ChatPromptTemplate

    init_kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "temperature": 0.0,
        "timeout": OPENROUTER_TIMEOUT_MS,
        "max_retries": 1,
        "app_url": os.environ.get("OPENROUTER_SITE_URL", "http://localhost:8000"),
        "app_title": os.environ.get("OPENROUTER_APP_NAME", "RecruitIQ"),
    }
    base_url = os.environ.get("OPENROUTER_API_BASE", "").strip()
    if base_url:
        init_kwargs["base_url"] = base_url

    llm = ChatOpenRouter(**init_kwargs)

    schema_json = json.dumps(ResumeExtractionSchema.model_json_schema(), indent=2)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert C2C technical recruiter and resume parser. "
                "Extract all factual details from the resume text and return ONLY a single valid JSON object "
                "matching the exact schema below. Do not include markdown fences, commentary, or extra text.\n"
                "STRICT RULES:\n"
                "1. Do NOT invent or guess any facts. Use null for missing scalar fields and [] for missing lists.\n"
                "2. Do NOT guess relocation_preference, work_authorization, availability, employer_email, or employer_phone unless explicitly stated in the resume; otherwise return null.\n"
                "3. Categorize skills cleanly into programming_languages, frameworks, cloud_platforms, databases, tools, and technical_skills (skills).\n"
                "4. Only populate skill_experience (list of {{skill, years}}) when the resume provides explicit evidence of years with that skill.\n"
                "5. Calculate total_experience_years from employment history if dates are clear; set experience_calculation_uncertain=true and explain in experience_uncertainty_notes if dates overlap or are unclear.\n\n"
                "Schema:\n{schema}",
            ),
            (
                "human",
                "Parse the following resume text:\n\n{resume_text}",
            ),
        ]
    )

    chain = prompt | llm
    payload = {"schema": schema_json, "resume_text": raw_text[:28000]}

    last_error: Exception | None = None
    for attempt in range(1, OPENROUTER_MAX_ATTEMPTS + 1):
        try:
            response = chain.invoke(payload)
            content = _extract_message_text(getattr(response, "content", ""))
            parsed = _extract_json_object(content)
            validated = ResumeExtractionSchema.model_validate(parsed)
            metadata = getattr(response, "response_metadata", None) or {}
            resolved_model = str(metadata.get("model_name") or "").strip() or model
            return validated.model_dump(), resolved_model
        except Exception as exc:
            last_error = exc
            if _is_non_retryable_openrouter_error(exc):
                raise RuntimeError(f"OpenRouter authentication/access error: {exc}") from exc
            if attempt < OPENROUTER_MAX_ATTEMPTS:
                time.sleep(1.5 * attempt)

    msg = str(last_error or "Unknown OpenRouter error")
    if "429" in msg or "rate limit" in msg.lower():
        raise RuntimeError(
            "OpenRouter free-tier rate limit reached while parsing. Please wait a moment and click 'Re-parse with AI'."
        ) from last_error
    raise RuntimeError(f"OpenRouter ({model}) failed after {OPENROUTER_MAX_ATTEMPTS} attempts: {msg}") from last_error


def _dedupe_str_list(items: list[str] | None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items or []:
        s = str(item or "").strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def _extract_linkedin_url(extracted: dict[str, Any]) -> str | None:
    direct = _coerce_optional_str(extracted.get("linkedin_url"))
    if direct and "linkedin.com" in direct.lower():
        return direct
    for link in extracted.get("links") or []:
        if "linkedin.com" in str(link).lower():
            return str(link).strip()
    return direct


def _analyze_employment_dates(experience: list[dict[str, Any]], total_years: float | None) -> list[str]:
    """Flag missing, unclear, or overlapping employment date ranges for human verification."""
    notes: list[str] = []
    if not experience:
        if total_years is None:
            notes.append("total_experience (no employment history dates found)")
        return notes

    year_ranges: list[tuple[int, int, str]] = []
    for item in experience:
        if not isinstance(item, dict):
            continue
        dur = str(item.get("duration") or "").strip()
        company = str(item.get("company") or item.get("role") or "Role").strip()
        if not dur:
            notes.append(f"unclear_dates:{company} (missing duration)")
            continue
        years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", dur)]
        if not years:
            notes.append(f"unclear_dates:{company} ('{dur}')")
            continue
        start_y = years[0]
        end_y = 2026 if re.search(r"\b(?:present|current|now|till\s+date)\b", dur, re.IGNORECASE) else (years[-1] if len(years) > 1 else years[0])
        year_ranges.append((start_y, end_y, company))

    year_ranges.sort(key=lambda r: r[0])
    for i in range(1, len(year_ranges)):
        prev_s, prev_e, prev_c = year_ranges[i - 1]
        cur_s, cur_e, cur_c = year_ranges[i]
        if cur_s < prev_e:
            notes.append(f"overlapping_dates:{prev_c} & {cur_c}")

    if total_years is None:
        notes.append("total_experience (could not verify total years)")
    return _dedupe_str_list(notes)


MANDATORY_CANDIDATE_FIELDS: tuple[str, ...] = (
    "full_name",
    "email",
    "phone",
    "linkedin_url",
    "current_location",
    "relocation_preference",
    "work_authorization",
    "availability",
    "total_experience",
    "current_employer",
    "employer_email",
    "employer_phone",
)


def build_standard_candidate_json(
    extracted: dict[str, Any],
    *,
    filename: str = "",
    parse_status: str = "COMPLETED",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standardized Candidate JSON structure from extracted resume fields and user confirmations."""
    # If already in standard shape, unwrap its sub-dicts cleanly
    if isinstance(extracted.get("candidate"), dict) and isinstance(extracted.get("professional_profile"), dict):
        base_cand = dict(extracted["candidate"])
        base_prof = dict(extracted["professional_profile"])
        base_exp = dict(extracted.get("experience_analysis") or {})
        base_meta = dict(extracted.get("metadata") or {})
    else:
        exp_list = extracted.get("experience") or []
        inferred_title = extracted.get("current_job_title") or (
            exp_list[0].get("role") if exp_list and isinstance(exp_list[0], dict) else None
        )
        prev_titles = _dedupe_str_list(
            list(extracted.get("previous_job_titles") or [])
            + [
                e.get("role", "")
                for e in (exp_list[1:] if len(exp_list) > 1 else [])
                if isinstance(e, dict) and e.get("role")
            ]
        )
        inferred_employer = extracted.get("current_employer") or (
            exp_list[0].get("company") if exp_list and isinstance(exp_list[0], dict) else None
        )
        merged_skills = _dedupe_str_list(
            list(extracted.get("skills") or [])
            + list(extracted.get("programming_languages") or [])
            + list(extracted.get("frameworks") or [])
            + list(extracted.get("cloud_platforms") or [])
            + list(extracted.get("databases") or [])
            + list(extracted.get("tools") or [])
        )
        total_yrs = extracted.get("total_experience_years")
        base_cand = {
            "full_name": _coerce_optional_str(extracted.get("full_name")),
            "email": _coerce_optional_str(extracted.get("email")),
            "phone": _coerce_optional_str(extracted.get("phone")),
            "linkedin_url": _extract_linkedin_url(extracted),
            "current_location": _coerce_optional_str(extracted.get("location")),
            "relocation_preference": _coerce_optional_str(extracted.get("relocation_preference")),
            "work_authorization": _coerce_optional_str(extracted.get("work_authorization")),
            "availability": _coerce_optional_str(extracted.get("availability")),
            "total_experience": total_yrs,
            "current_employer": _coerce_optional_str(inferred_employer),
            "employer_email": _coerce_optional_str(extracted.get("employer_email")),
            "employer_phone": _coerce_optional_str(extracted.get("employer_phone")),
        }
        base_prof = {
            "professional_summary": _coerce_optional_str(extracted.get("summary")) or "",
            "current_job_title": _coerce_optional_str(inferred_title) or "",
            "previous_job_titles": prev_titles,
            "primary_domain": _coerce_optional_str(extracted.get("primary_domain")) or "",
            "secondary_domains": _dedupe_str_list(extracted.get("secondary_domains")),
            "technical_skills": merged_skills,
            "programming_languages": _dedupe_str_list(extracted.get("programming_languages")),
            "frameworks": _dedupe_str_list(extracted.get("frameworks")),
            "cloud_platforms": _dedupe_str_list(extracted.get("cloud_platforms")),
            "databases": _dedupe_str_list(extracted.get("databases")),
            "tools": _dedupe_str_list(extracted.get("tools")),
            "certifications": _dedupe_str_list(extracted.get("certifications")),
            "education": extracted.get("education") or [],
            "employment_history": exp_list,
            "projects": extracted.get("projects") or [],
            "key_achievements": _dedupe_str_list(extracted.get("key_achievements")),
            "industry_experience": _dedupe_str_list(extracted.get("industry_experience")),
            "core_competencies": _dedupe_str_list(extracted.get("core_competencies")),
        }
        base_exp = {
            "total_experience_years": total_yrs,
            "relevant_experience_years": extracted.get("relevant_experience_years"),
            "skill_experience": extracted.get("skill_experience") or [],
            "seniority_level": _coerce_optional_str(extracted.get("seniority_level")) or "",
        }
        base_meta = {}

    if overrides:
        for key in (
            "full_name", "email", "phone", "linkedin_url", "current_location",
            "relocation_preference", "work_authorization", "availability",
            "current_employer", "employer_email", "employer_phone",
        ):
            if key in overrides:
                base_cand[key] = _coerce_optional_str(overrides[key])
        if "total_experience" in overrides or "total_experience_years" in overrides:
            raw_yrs = overrides.get("total_experience", overrides.get("total_experience_years"))
            if raw_yrs in (None, ""):
                base_cand["total_experience"] = None
                base_exp["total_experience_years"] = None
            else:
                try:
                    val = float(raw_yrs)
                    base_cand["total_experience"] = val
                    base_exp["total_experience_years"] = val
                except (TypeError, ValueError):
                    pass

    missing_fields = [
        f for f in MANDATORY_CANDIDATE_FIELDS
        if base_cand.get(f) in (None, "", [])
    ]
    verify_notes = _analyze_employment_dates(
        base_prof.get("employment_history") or [],
        base_exp.get("total_experience_years"),
    )
    if extracted.get("experience_calculation_uncertain"):
        for note in extracted.get("experience_uncertainty_notes") or []:
            verify_notes.append(str(note))
    for f in ("relocation_preference", "work_authorization", "availability", "employer_email", "employer_phone"):
        if f in missing_fields:
            verify_notes.append(f"{f} (requires consultant confirmation)")

    return {
        "candidate": base_cand,
        "professional_profile": base_prof,
        "experience_analysis": base_exp,
        "metadata": {
            "resume_filename": filename or base_meta.get("resume_filename") or "",
            "extraction_status": parse_status or base_meta.get("extraction_status") or "COMPLETED",
            "missing_fields": missing_fields,
            "requires_verification": _dedupe_str_list(verify_notes),
        },
    }


def _decode_resume_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if not row:
        return None
    data = dict(row)
    data.pop("storage_path", None)
    for key in (
        "skills",
        "experience",
        "education",
        "projects",
        "certifications",
        "languages",
        "links",
        "preferred_roles",
    ):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            try:
                data[key] = json.loads(val)
            except ValueError:
                data[key] = []
        elif val is None:
            data[key] = []
    if isinstance(data.get("extracted_json"), str) and data["extracted_json"].strip():
        try:
            data["extracted_json"] = json.loads(data["extracted_json"])
        except ValueError:
            pass

    ext_obj = data.get("extracted_json") if isinstance(data.get("extracted_json"), dict) else {}
    overrides = {
        "full_name": data.get("full_name"),
        "email": data.get("email"),
        "phone": data.get("phone"),
        "linkedin_url": data.get("linkedin_url"),
        "current_location": data.get("location"),
        "relocation_preference": data.get("relocation_preference"),
        "work_authorization": data.get("work_authorization"),
        "availability": data.get("availability"),
        "total_experience": data.get("total_experience_years"),
        "current_employer": data.get("current_employer"),
        "employer_email": data.get("employer_email"),
        "employer_phone": data.get("employer_phone"),
    }
    # Only apply non-None column overrides if extracted_json doesn't already have them
    if ext_obj and isinstance(ext_obj.get("candidate"), dict):
        data["candidate_json"] = build_standard_candidate_json(
            ext_obj,
            filename=data.get("filename") or "",
            parse_status=data.get("parse_status") or "COMPLETED",
            overrides={k: v for k, v in overrides.items() if v is not None},
        )
    else:
        data["candidate_json"] = build_standard_candidate_json(
            {**data, **(ext_obj or {})},
            filename=data.get("filename") or "",
            parse_status=data.get("parse_status") or "COMPLETED",
        )
    data["missing_fields"] = data["candidate_json"]["metadata"]["missing_fields"]
    data["requires_verification"] = data["candidate_json"]["metadata"]["requires_verification"]
    return data


def get_user_resume(conn: sqlite3.Connection, user_id: int) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM user_resumes WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    return _decode_resume_row(row)


def _store_extracted_fields(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    extracted: dict[str, Any],
    ai_model: str,
) -> None:
    row = conn.execute(
        "SELECT filename, relocation_preference, work_authorization, availability, current_employer, employer_email, employer_phone, linkedin_url "
        "FROM user_resumes WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    filename = row["filename"] if row else ""
    cand_json = build_standard_candidate_json(
        extracted,
        filename=filename,
        parse_status="COMPLETED",
    )
    cand = cand_json["candidate"]
    prof = cand_json["professional_profile"]

    conn.execute(
        """UPDATE user_resumes SET
            full_name = ?,
            email = ?,
            phone = ?,
            linkedin_url = ?,
            location = ?,
            summary = ?,
            skills = ?,
            total_experience_years = ?,
            experience = ?,
            education = ?,
            projects = ?,
            certifications = ?,
            languages = ?,
            links = ?,
            preferred_roles = ?,
            work_authorization = ?,
            relocation_preference = ?,
            availability = ?,
            current_employer = ?,
            employer_email = ?,
            employer_phone = ?,
            parse_status = 'COMPLETED',
            parse_error = NULL,
            ai_provider = 'openrouter',
            ai_model = ?,
            extracted_json = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE user_id = ?""",
        (
            cand.get("full_name"),
            cand.get("email"),
            cand.get("phone"),
            cand.get("linkedin_url"),
            cand.get("current_location"),
            prof.get("professional_summary"),
            json.dumps(prof.get("technical_skills") or [], ensure_ascii=False),
            cand.get("total_experience"),
            json.dumps(prof.get("employment_history") or [], ensure_ascii=False),
            json.dumps(prof.get("education") or [], ensure_ascii=False),
            json.dumps(prof.get("projects") or [], ensure_ascii=False),
            json.dumps(prof.get("certifications") or [], ensure_ascii=False),
            json.dumps(extracted.get("languages") or [], ensure_ascii=False),
            json.dumps(extracted.get("links") or [], ensure_ascii=False),
            json.dumps(extracted.get("preferred_roles") or [], ensure_ascii=False),
            cand.get("work_authorization"),
            cand.get("relocation_preference"),
            cand.get("availability"),
            cand.get("current_employer"),
            cand.get("employer_email"),
            cand.get("employer_phone"),
            ai_model,
            json.dumps(cand_json, ensure_ascii=False),
            user_id,
        ),
    )


def update_candidate_details(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Allow the user/consultant to review, confirm, and fill missing mandatory candidate details."""
    row = conn.execute("SELECT * FROM user_resumes WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        raise LookupError("No uploaded resume found for this user.")

    current = _decode_resume_row(row) or {}
    base_json = current.get("candidate_json") or {}
    updated_json = build_standard_candidate_json(
        base_json,
        filename=current.get("filename") or "",
        parse_status=current.get("parse_status") or "COMPLETED",
        overrides=updates,
    )
    cand = updated_json["candidate"]

    conn.execute(
        """UPDATE user_resumes SET
            full_name = ?,
            email = ?,
            phone = ?,
            linkedin_url = ?,
            location = ?,
            relocation_preference = ?,
            work_authorization = ?,
            availability = ?,
            total_experience_years = ?,
            current_employer = ?,
            employer_email = ?,
            employer_phone = ?,
            extracted_json = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE user_id = ?""",
        (
            cand.get("full_name"),
            cand.get("email"),
            cand.get("phone"),
            cand.get("linkedin_url"),
            cand.get("current_location"),
            cand.get("relocation_preference"),
            cand.get("work_authorization"),
            cand.get("availability"),
            cand.get("total_experience"),
            cand.get("current_employer"),
            cand.get("employer_email"),
            cand.get("employer_phone"),
            json.dumps(updated_json, ensure_ascii=False),
            user_id,
        ),
    )
    return get_user_resume(conn, user_id) or {}


def save_and_parse_resume(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    filename: str,
    content_type: str | None,
    data_bytes: bytes,
    parser_fn: Callable[[str], tuple[dict[str, Any], str]] | None = None,
) -> dict[str, Any]:
    """Save the user's PDF/DOC/DOCX resume, extract text, and parse via OpenRouter + LangChain."""
    safe_name = _sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF, DOC, and DOCX resume files are supported.")
    if not data_bytes:
        raise ValueError("Uploaded resume file is empty.")
    if len(data_bytes) > MAX_RESUME_BYTES:
        raise ValueError("Resume file exceeds the 10 MB limit.")

    raw_text = extract_resume_text(safe_name, data_bytes)
    if not raw_text.strip():
        raise ValueError("Could not extract readable text from this resume file.")

    # Save new file first, remember old path to clean up after DB upsert succeeds
    prev = conn.execute("SELECT storage_path FROM user_resumes WHERE user_id = ?", (user_id,)).fetchone()
    old_storage_path = prev["storage_path"] if prev and prev["storage_path"] else None

    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    disk_name = f"u{user_id}_{uuid.uuid4().hex}_{safe_name}"
    dest = RESUMES_DIR / disk_name
    dest.write_bytes(data_bytes)

    resolved_ct = (content_type or "").strip() or (
        "application/pdf"
        if ext == ".pdf"
        else "application/msword"
        if ext == ".doc"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

    conn.execute(
        """INSERT INTO user_resumes
        (user_id, filename, content_type, file_size, storage_path, raw_text, parse_status, parse_error, uploaded_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, 'PENDING', NULL, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        ON CONFLICT(user_id) DO UPDATE SET
            filename = excluded.filename,
            content_type = excluded.content_type,
            file_size = excluded.file_size,
            storage_path = excluded.storage_path,
            raw_text = excluded.raw_text,
            full_name = NULL,
            email = NULL,
            phone = NULL,
            linkedin_url = NULL,
            location = NULL,
            summary = NULL,
            skills = NULL,
            total_experience_years = NULL,
            experience = NULL,
            education = NULL,
            projects = NULL,
            certifications = NULL,
            languages = NULL,
            links = NULL,
            preferred_roles = NULL,
            work_authorization = NULL,
            relocation_preference = NULL,
            availability = NULL,
            current_employer = NULL,
            employer_email = NULL,
            employer_phone = NULL,
            ai_model = NULL,
            extracted_json = NULL,
            parse_status = 'PENDING',
            parse_error = NULL,
            uploaded_at = CURRENT_TIMESTAMP,
            updated_at = CURRENT_TIMESTAMP""",
        (user_id, safe_name, resolved_ct, len(data_bytes), str(dest), raw_text),
    )

    if old_storage_path and old_storage_path != str(dest):
        try:
            old_path = Path(old_storage_path)
            if old_path.exists():
                old_path.unlink()
        except OSError:
            pass

    from modules.services.resume_customizer import invalidate_unsent_customized_resumes
    invalidate_unsent_customized_resumes(conn, user_id)
    # Release SQLite write lock before making the external OpenRouter HTTP call
    conn.commit()

    parse = parser_fn or parse_resume_with_openrouter
    try:
        extracted, model_name = parse(raw_text)
        _store_extracted_fields(conn, user_id=user_id, extracted=extracted, ai_model=model_name)
    except ResumeConfigError as exc:
        conn.execute(
            "UPDATE user_resumes SET parse_status = 'NEEDS_API_KEY', parse_error = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
            (str(exc)[:500], user_id),
        )
    except Exception as exc:
        conn.execute(
            "UPDATE user_resumes SET parse_status = 'FAILED', parse_error = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
            (str(exc)[:500], user_id),
        )

    return get_user_resume(conn, user_id) or {}


def reparse_user_resume(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    parser_fn: Callable[[str], tuple[dict[str, Any], str]] | None = None,
) -> dict[str, Any]:
    """Re-run OpenRouter + LangChain extraction on the user's already-uploaded resume."""
    row = conn.execute(
        "SELECT raw_text FROM user_resumes WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    if not row:
        raise LookupError("No uploaded resume found for this user.")
    raw_text = (row["raw_text"] or "").strip()
    if not raw_text:
        raise ValueError("Stored resume has no extracted text to parse.")

    parse = parser_fn or parse_resume_with_openrouter
    try:
        extracted, model_name = parse(raw_text)
        _store_extracted_fields(conn, user_id=user_id, extracted=extracted, ai_model=model_name)
    except ResumeConfigError as exc:
        conn.execute(
            "UPDATE user_resumes SET parse_status = 'NEEDS_API_KEY', parse_error = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
            (str(exc)[:500], user_id),
        )
    except Exception as exc:
        conn.execute(
            "UPDATE user_resumes SET parse_status = 'FAILED', parse_error = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
            (str(exc)[:500], user_id),
        )

    return get_user_resume(conn, user_id) or {}


def delete_user_resume(conn: sqlite3.Connection, user_id: int) -> bool:
    row = conn.execute("SELECT storage_path FROM user_resumes WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return False
    from modules.services.resume_customizer import invalidate_unsent_customized_resumes
    invalidate_unsent_customized_resumes(conn, user_id)
    conn.execute("DELETE FROM user_resumes WHERE user_id = ?", (user_id,))
    try:
        p = Path(row["storage_path"])
        if p.exists():
            p.unlink()
    except OSError:
        pass
    return True


class CandidateJobMatchSchema(BaseModel):
    overall_score: float = Field(default=0.0, ge=0.0, le=100.0)
    suitability: str = "PARTIAL_MATCH"
    matching_skills: list[str] = Field(default_factory=list)
    missing_mandatory_skills: list[str] = Field(default_factory=list)
    additional_relevant_skills: list[str] = Field(default_factory=list)
    relevant_experience: str = ""
    experience_gaps: str = ""
    skill_categories: list[dict[str, Any]] = Field(default_factory=list)
    intro_summary: str = ""
    match_rationale: str = ""


def _parse_json_list(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, list):
        return _dedupe_str_list([str(x) for x in val])
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return _dedupe_str_list([str(x) for x in parsed])
            except ValueError:
                pass
        return _dedupe_str_list([x.strip() for x in re.split(r"[,;\n]+", s) if x.strip()])
    return []


def _deterministic_candidate_job_match(
    candidate_json: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    prof = candidate_json.get("professional_profile") or {}
    exp_analysis = candidate_json.get("experience_analysis") or {}
    cand = candidate_json.get("candidate") or {}

    langs = set(s.lower() for s in (prof.get("programming_languages") or []))
    frameworks = set(s.lower() for s in (prof.get("frameworks") or []))
    clouds = set(s.lower() for s in (prof.get("cloud_platforms") or []))
    dbs = set(s.lower() for s in (prof.get("databases") or []))
    tools = set(s.lower() for s in (prof.get("tools") or []))
    all_cand_skills = _dedupe_str_list(
        list(prof.get("technical_skills") or [])
        + list(prof.get("programming_languages") or [])
        + list(prof.get("frameworks") or [])
        + list(prof.get("cloud_platforms") or [])
        + list(prof.get("databases") or [])
        + list(prof.get("tools") or [])
        + list(prof.get("core_competencies") or [])
    )

    job_desc = str(job.get("original_content") or job.get("summary") or "").strip()
    job_title = str(job.get("job_title") or "").strip()
    company = str(job.get("company_name") or "").strip()
    req_skills = _parse_json_list(job.get("required_skills"))
    jd_blob = f"{job_title} {job_desc} {' '.join(req_skills)}".lower()

    def _skill_in_jd(skill: str) -> bool:
        sl = skill.strip().lower()
        if not sl:
            return False
        if sl.isalnum():
            return bool(re.search(rf"\b{re.escape(sl)}\b", jd_blob))
        return sl in jd_blob

    matching_skills: list[str] = []
    for sk in all_cand_skills:
        if _skill_in_jd(sk):
            matching_skills.append(sk)

    cand_lower = {s.lower() for s in all_cand_skills}
    missing_mandatory = [
        r for r in req_skills
        if r.lower() not in cand_lower and not any(r.lower() in c or c in r.lower() for c in cand_lower)
    ]

    # Additional relevant skills (e.g. from same domain or projects not directly in req_skills)
    additional_relevant = [
        sk for sk in all_cand_skills
        if sk not in matching_skills and any(
            w in jd_blob for w in re.findall(r"[a-z0-9]{3,}", sk.lower())
        )
    ][:6]

    # Group matching skills dynamically into categories based on candidate profile buckets
    cat_lang_fw = [s for s in matching_skills if s.lower() in langs or s.lower() in frameworks]
    cat_cloud_db_tools = [s for s in matching_skills if s.lower() in clouds or s.lower() in dbs or s.lower() in tools]
    cat_other = [s for s in matching_skills if s not in cat_lang_fw and s not in cat_cloud_db_tools]

    skill_categories: list[dict[str, Any]] = []
    if cat_lang_fw:
        skill_categories.append({"category": "Core Languages & Frameworks", "skills": cat_lang_fw})
    if cat_cloud_db_tools:
        skill_categories.append({"category": "Cloud, Databases & Tools", "skills": cat_cloud_db_tools})
    if cat_other:
        skill_categories.append({"category": "Domain & Additional Relevant Experience", "skills": cat_other})
    if not skill_categories and matching_skills:
        skill_categories.append({"category": "Relevant Technical Skills", "skills": matching_skills[:8]})

    # Compute factual score
    if req_skills:
        skill_ratio = len([r for r in req_skills if r not in missing_mandatory]) / max(len(req_skills), 1)
    elif matching_skills:
        skill_ratio = min(1.0, len(matching_skills) / 5.0)
    else:
        skill_ratio = 0.0

    title_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", job_title.lower()) if t not in {"senior", "lead", "junior", "developer", "engineer"}}
    cand_titles = " ".join([str(prof.get("current_job_title") or "")] + list(prof.get("previous_job_titles") or [])).lower()
    title_overlap = bool(title_tokens and any(t in cand_titles for t in title_tokens))

    score = round(min(100.0, (skill_ratio * 70.0) + (20.0 if title_overlap else 0.0) + (10.0 if prof.get("employment_history") else 0.0)), 1)
    if score >= 75:
        suitability = "STRONG_MATCH"
    elif score >= 55:
        suitability = "GOOD_MATCH"
    elif score >= 35:
        suitability = "PARTIAL_MATCH"
    elif score >= 15:
        suitability = "WEAK_MATCH"
    else:
        suitability = "NOT_SUITABLE"

    yrs = exp_analysis.get("total_experience_years") or cand.get("total_experience")
    title_label = prof.get("current_job_title") or "software engineering"
    relevant_exp = (
        f"{yrs} years of overall experience including {title_label}."
        if yrs is not None
        else f"Experience in {title_label} based on uploaded resume."
    )
    exp_gaps = (
        f"Missing listed skills: {', '.join(missing_mandatory[:6])}."
        if missing_mandatory
        else "No major mandatory skill gaps identified from the job description."
    )

    org_text = f" at {company}" if company else ""
    intro_summary = (
        f"I came across your opening for {job_title or 'this role'}{org_text} and wanted to share a candidate profile for your consideration."
    )

    return {
        "overall_score": score,
        "suitability": suitability,
        "matching_skills": matching_skills,
        "missing_mandatory_skills": missing_mandatory,
        "additional_relevant_skills": additional_relevant,
        "relevant_experience": relevant_exp,
        "experience_gaps": exp_gaps,
        "skill_categories": skill_categories,
        "intro_summary": intro_summary,
        "match_rationale": f"Matched {len(matching_skills)} skills against {job_title or 'job'} requirements ({suitability}).",
    }


def evaluate_candidate_job_match(
    candidate_json: dict[str, Any],
    job: dict[str, Any],
    *,
    use_ai: bool = True,
) -> dict[str, Any]:
    """Compare Candidate JSON against a USA-eligible LinkedIn job using AI with factual fallback."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if use_ai and api_key:
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_openrouter import ChatOpenRouter

            model = os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL
            llm = ChatOpenRouter(
                model=model,
                api_key=api_key,
                temperature=0.0,
                timeout=60_000,
                max_retries=1,
                app_url=os.environ.get("OPENROUTER_SITE_URL", "http://localhost:8000"),
                app_title=os.environ.get("OPENROUTER_APP_NAME", "RecruitIQ"),
            )
            schema_json = json.dumps(CandidateJobMatchSchema.model_json_schema(), indent=2)
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are an honest C2C technical recruiter matching a candidate profile against a USA LinkedIn job. "
                        "Return ONLY valid JSON matching the schema. "
                        "STRICT RULES:\n"
                        "1. Compare candidate summary, job titles, technical_skills, programming_languages, frameworks, cloud_platforms, databases, tools, employment_history, projects, experience, seniority_level, certifications, and education.\n"
                        "2. NEVER fabricate candidate skills or inflate the score.\n"
                        "3. Only include skills in matching_skills and skill_categories that genuinely exist in BOTH the candidate JSON and the job description.\n"
                        "4. skill_categories must be a list of objects: [{{\"category\": \"...\", \"skills\": [\"...\"]}}].\n"
                        "5. intro_summary must be a concise, factual 1-2 sentence opening paragraph referencing the job title, company name (if known), and candidate alignment.\n"
                        "6. suitability must be one of STRONG_MATCH, GOOD_MATCH, PARTIAL_MATCH, WEAK_MATCH, NOT_SUITABLE.\n\n"
                        "Schema:\n{schema}",
                    ),
                    (
                        "human",
                        "CANDIDATE JSON:\n{candidate_json}\n\nJOB DETAILS:\n{job_json}",
                    ),
                ]
            )
            resp = (prompt | llm).invoke({
                "schema": schema_json,
                "candidate_json": json.dumps(candidate_json, ensure_ascii=False)[:14000],
                "job_json": json.dumps(job, ensure_ascii=False)[:10000],
            })
            parsed = _extract_json_object(_extract_message_text(getattr(resp, "content", "")))
            validated = CandidateJobMatchSchema.model_validate(parsed)
            return validated.model_dump()
        except Exception:
            pass

    return _deterministic_candidate_job_match(candidate_json, job)


def match_candidate_to_jobs(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    job_ids: list[int] | None = None,
    use_ai: bool = True,
) -> dict[str, Any]:
    """Run USA-only pre-filter and candidate-job matching, persisting results to candidate_job_matches."""
    resume = get_user_resume(conn, user_id)
    if not resume:
        raise LookupError("Upload and parse a candidate resume before matching jobs.")
    candidate_json = resume.get("candidate_json") or {}
    resume_id = resume.get("resume_id")

    sql = """
        SELECT j.*, ps.original_content, ps.post_url
        FROM job_requirements j
        LEFT JOIN post_sources ps ON ps.job_id = j.id
    """
    params: list[Any] = []
    if job_ids:
        placeholders = ",".join("?" for _ in job_ids)
        sql += f" WHERE j.id IN ({placeholders})"
        params.extend(int(jid) for jid in job_ids)
    sql += " ORDER BY j.id DESC LIMIT 100"

    rows = conn.execute(sql, params).fetchall()
    from modules.filtering import evaluate_usa_job_location, job_matches_candidate_experience

    candidate_years = (candidate_json.get("candidate") or {}).get("total_experience")
    if candidate_years is None:
        candidate_years = (candidate_json.get("experience_analysis") or {}).get("total_experience_years")

    matched: list[dict[str, Any]] = []
    rejected_non_usa: list[dict[str, Any]] = []
    rejected_experience: list[dict[str, Any]] = []

    for row in rows:
        job = dict(row)
        is_usa, usa_status, usa_reason = evaluate_usa_job_location(job)
        if not is_usa:
            rejected_non_usa.append({
                "job_id": job["id"],
                "job_title": job.get("job_title"),
                "status": usa_status,
                "reason": usa_reason,
            })
            continue
        if not job_matches_candidate_experience(job, candidate_years):
            rejected_experience.append({
                "job_id": job["id"],
                "job_title": job.get("job_title"),
                "experience": job.get("experience"),
                "reason": f"Required experience exceeds candidate experience ({candidate_years} years).",
            })
            continue

        result = evaluate_candidate_job_match(candidate_json, job, use_ai=use_ai)
        conn.execute(
            """INSERT INTO candidate_job_matches (
                user_id, resume_id, job_id, overall_score, suitability,
                matching_skills, missing_mandatory_skills, additional_relevant_skills,
                relevant_experience, experience_gaps, skill_categories_json,
                intro_summary, match_rationale, match_payload_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id, job_id) DO UPDATE SET
                resume_id = excluded.resume_id,
                overall_score = excluded.overall_score,
                suitability = excluded.suitability,
                matching_skills = excluded.matching_skills,
                missing_mandatory_skills = excluded.missing_mandatory_skills,
                additional_relevant_skills = excluded.additional_relevant_skills,
                relevant_experience = excluded.relevant_experience,
                experience_gaps = excluded.experience_gaps,
                skill_categories_json = excluded.skill_categories_json,
                intro_summary = excluded.intro_summary,
                match_rationale = excluded.match_rationale,
                match_payload_json = excluded.match_payload_json,
                updated_at = CURRENT_TIMESTAMP""",
            (
                user_id,
                resume_id,
                job["id"],
                float(result.get("overall_score") or 0.0),
                str(result.get("suitability") or "PARTIAL_MATCH"),
                json.dumps(result.get("matching_skills") or [], ensure_ascii=False),
                json.dumps(result.get("missing_mandatory_skills") or [], ensure_ascii=False),
                json.dumps(result.get("additional_relevant_skills") or [], ensure_ascii=False),
                str(result.get("relevant_experience") or ""),
                str(result.get("experience_gaps") or ""),
                json.dumps(result.get("skill_categories") or [], ensure_ascii=False),
                str(result.get("intro_summary") or ""),
                str(result.get("match_rationale") or ""),
                json.dumps(result, ensure_ascii=False),
            ),
        )
        # Commit each match immediately so slow AI calls never hold a SQLite write lock
        conn.commit()
        matched.append({
            "job_id": job["id"],
            "job_title": job.get("job_title"),
            "company_name": job.get("company_name"),
            "location": job.get("location"),
            **result,
        })

    matched.sort(key=lambda x: x["overall_score"], reverse=True)
    return {
        "matched_count": len(matched),
        "rejected_non_usa_count": len(rejected_non_usa),
        "rejected_experience_count": len(rejected_experience),
        "matches": matched,
        "rejected_non_usa": rejected_non_usa,
        "rejected_experience": rejected_experience,
    }


def list_candidate_job_matches(conn: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT m.*, j.job_title, j.company_name, j.location, j.country, j.work_mode, j.contract_type,
                  ps.post_url
           FROM candidate_job_matches m
           JOIN job_requirements j ON j.id = m.job_id
           LEFT JOIN post_sources ps ON ps.job_id = j.id
           WHERE m.user_id = ?
           ORDER BY m.overall_score DESC, m.match_id DESC""",
        (user_id,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        for jkey in ("matching_skills", "missing_mandatory_skills", "additional_relevant_skills", "skill_categories_json", "match_payload_json"):
            if isinstance(item.get(jkey), str) and item[jkey].strip():
                try:
                    item[jkey] = json.loads(item[jkey])
                except ValueError:
                    pass
        out.append(item)
    return out
