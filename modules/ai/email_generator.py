"""Qwen-powered email draft generator with deterministic fallback."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from modules.ai.prompts.email_prompts import build_email_generation_prompt
from modules.ai.qwen_client import call_qwen_json


class GeneratedEmailSchema(BaseModel):
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)
    personalization_reason: str = ""
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class CandidateIntroSchema(BaseModel):
    intro_paragraph: str = Field(min_length=1)
    skill_categories: list[dict[str, Any]] = Field(default_factory=list)
    personalization_reason: str = ""
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


def _flag_or_val(val: Any, label: str = "Requires Verification") -> str:
    if val is None:
        return f"[{label}]"
    s = str(val).strip()
    return s if s else f"[{label}]"


def _build_candidate_submission_email(
    *,
    tone: str,
    opportunity_context: dict[str, Any],
    user_profile: dict[str, Any],
    candidate_json: dict[str, Any],
    match_result: dict[str, Any] | None = None,
    sender_work_email: str | None = None,
) -> dict[str, Any]:
    """Build a C2C Candidate Submission email following the exact required template."""
    cand = candidate_json.get("candidate") or {}
    prof = candidate_json.get("professional_profile") or {}
    exp_a = candidate_json.get("experience_analysis") or {}
    match = match_result or {}

    job_title = (opportunity_context.get("job_title") or "Open Requirement").strip()
    company_name = (opportunity_context.get("company_name") or "").strip()
    raw_recruiter_name = (opportunity_context.get("recruiter_name") or "").strip()
    recruiter_name = raw_recruiter_name if raw_recruiter_name else "Hiring Manager"
    recruiter_email = (opportunity_context.get("recruiter_email") or "").strip()
    recruiter_phone = (opportunity_context.get("recruiter_phone") or "").strip()

    original_jd = (
        opportunity_context.get("original_content")
        or opportunity_context.get("summary")
        or "[Original LinkedIn Job Description Unavailable]"
    ).strip()
    raw_post_url = (opportunity_context.get("post_url") or "").strip()
    post_url = raw_post_url if raw_post_url and not raw_post_url.startswith("[") else ""

    raw_full_name = _flag_or_val(cand.get("full_name"), "Candidate Name - Requires Verification")
    cand_name = raw_full_name.title() if raw_full_name.isupper() else raw_full_name
    cand_email = _flag_or_val(cand.get("email"), "Email - Requires Verification")
    cand_phone = _flag_or_val(cand.get("phone"), "Phone - Requires Verification")
    cand_linkedin = _flag_or_val(cand.get("linkedin_url"), "LinkedIn URL - Requires Verification")
    cand_location = _flag_or_val(cand.get("current_location"), "Location - Requires Verification")
    cand_relocate = _flag_or_val(cand.get("relocation_preference"), "Requires Consultant Confirmation")
    cand_auth = _flag_or_val(cand.get("work_authorization"), "Requires Consultant Confirmation")
    cand_avail = _flag_or_val(cand.get("availability"), "Requires Consultant Confirmation")

    raw_yrs = cand.get("total_experience") if cand.get("total_experience") is not None else exp_a.get("total_experience_years")
    cand_exp = f"{raw_yrs} Years" if raw_yrs is not None else "[Total Experience - Requires Verification]"

    # Dynamic matching skills categorized strictly from verified candidate profile + JD overlap
    matching_skills = [str(s).strip() for s in (match.get("matching_skills") or []) if str(s).strip()]
    skill_categories = match.get("skill_categories") or match.get("skill_categories_json") or []

    langs_fw_set = {
        str(s).strip().lower()
        for s in (prof.get("programming_languages") or []) + (prof.get("frameworks") or [])
        if str(s).strip()
    }
    cloud_tools_set = {
        str(s).strip().lower()
        for s in (prof.get("cloud_platforms") or []) + (prof.get("databases") or []) + (prof.get("tools") or [])
        if str(s).strip()
    }

    core_skills: list[str] = []
    cloud_tools: list[str] = []
    domain_exp_items: list[str] = []

    for cat in skill_categories:
        if not isinstance(cat, dict):
            continue
        cname = str(cat.get("category") or "").strip().lower()
        cskills = [str(s).strip() for s in (cat.get("skills") or []) if str(s).strip()]
        if not cskills:
            continue
        if "language" in cname or "framework" in cname or "core" in cname:
            core_skills.extend(s for s in cskills if s not in core_skills)
        elif "cloud" in cname or "database" in cname or "tool" in cname:
            cloud_tools.extend(s for s in cskills if s not in cloud_tools)
        else:
            domain_exp_items.extend(s for s in cskills if s not in domain_exp_items)

    for sk in matching_skills:
        low = sk.lower()
        if low in langs_fw_set and sk not in core_skills:
            core_skills.append(sk)
        elif low in cloud_tools_set and sk not in cloud_tools:
            cloud_tools.append(sk)
        elif sk not in core_skills and sk not in cloud_tools and sk not in domain_exp_items:
            domain_exp_items.append(sk)

    # Fallback to verified resume buckets if JD had sparse explicit overlap (never invent skills)
    if not core_skills:
        verified_core = [
            str(s).strip()
            for s in (prof.get("programming_languages") or []) + (prof.get("frameworks") or [])
            if str(s).strip()
        ]
        core_skills = verified_core[:6]
    if not cloud_tools:
        verified_tools = [
            str(s).strip()
            for s in (prof.get("cloud_platforms") or []) + (prof.get("databases") or []) + (prof.get("tools") or [])
            if str(s).strip()
        ]
        cloud_tools = verified_tools[:6]

    core_skills_text = ", ".join(core_skills) if core_skills else "Verified in attached resume"
    cloud_tools_text = ", ".join(cloud_tools) if cloud_tools else "Verified in attached resume"

    relevant_exp_summary = (match.get("relevant_experience") or "").strip()
    if not relevant_exp_summary:
        domain_parts = [
            str(x).strip()
            for x in [prof.get("primary_domain"), prof.get("current_job_title")]
            if x and str(x).strip()
        ]
        if domain_exp_items:
            relevant_exp_summary = ", ".join(domain_exp_items)
        elif domain_parts:
            relevant_exp_summary = ", ".join(domain_parts)
        else:
            relevant_exp_summary = f"{cand_exp} of hands-on experience"
    elif domain_exp_items:
        relevant_exp_summary = f"{', '.join(domain_exp_items)} ({relevant_exp_summary})"

    # Sender signature (assigned JP IT Staffing work email, never candidate's personal email)
    sender_name = (user_profile.get("full_name") or "").strip()
    sender_company = (user_profile.get("company_name") or "JP IT Staffing").strip()
    sender_designation = (user_profile.get("designation") or "JP IT Staffing").strip()
    work_email = (sender_work_email or user_profile.get("email") or "").strip()
    custom_sig = (user_profile.get("email_signature") or "").strip()

    sig_lines = ["Best regards,"]
    if custom_sig:
        sig_lines.append(custom_sig)
    else:
        if sender_name:
            sig_lines.append(sender_name)
        sig_lines.append(sender_designation if "jp it staffing" in sender_designation.lower() else sender_company)
        if work_email:
            sig_lines.append(work_email)

    subject = f"Candidate Submission – {job_title} – {cand_name}"

    recruiter_contact_lines = [
        "Recruiter Contact Information:",
        f"Recruiter Name: {recruiter_name}",
    ]
    if recruiter_email:
        recruiter_contact_lines.append(f"Recruiter Email: {recruiter_email}")
    if recruiter_phone:
        recruiter_contact_lines.append(f"Recruiter Phone: {recruiter_phone}")
    if company_name:
        recruiter_contact_lines.append(f"Company: {company_name}")

    body_parts = [
        f"Dear {recruiter_name},",
        "",
        f"I came across your opening for {job_title} and wanted to share a candidate profile for your consideration.",
        "",
        "My candidate has hands-on experience in the following areas:",
        f"Core Languages & Frameworks: {core_skills_text}",
        f"Cloud, Databases & Tools: {cloud_tools_text}",
        f"Domain & Additional Relevant Experience: {relevant_exp_summary}",
        "",
        "These skills and experience align with the requirements of your opening, and I would welcome the opportunity to have this candidate considered for the position.",
        "",
        "Please find the submission details below for your review:",
        "",
        "CANDIDATE SUBMISSION DETAILS:",
        f"Full Name: {cand_name}",
        f"Email Address: {cand_email}",
        f"Phone: {cand_phone}",
        f"LinkedIn: {cand_linkedin}",
        f"Current Location: {cand_location}",
        f"Open to Relocate: {cand_relocate}",
        f"Work Authorization: {cand_auth}",
        f"Availability: {cand_avail}",
        f"Total Experience: {cand_exp}",
        "",
        "JOB DESCRIPTION:",
        original_jd,
        "",
        *recruiter_contact_lines,
    ]

    if post_url:
        body_parts.extend([
            "",
            "Original LinkedIn Job Post URL:",
            post_url,
        ])

    body_parts.extend([
        "",
        "Please find the candidate's resume attached for your review.",
        "",
        "The candidate is available for an interview. Please let me know if you require any additional information.",
        "",
        "Thank you for your time and consideration. I look forward to hearing from you.",
        "",
        *sig_lines,
    ])

    return {
        "subject": subject,
        "body": "\n".join(body_parts),
        "personalization_reason": match.get("match_rationale") or "Generated from candidate resume JSON and matched job requirements.",
        "confidence": float(match.get("overall_score", 75.0)) / 100.0 if match.get("overall_score") is not None else 0.8,
    }


def generate_personalized_email(
    *,
    email_type: str,
    tone: str,
    opportunity_context: dict[str, Any],
    user_profile: dict[str, Any],
    candidate_json: dict[str, Any] | None = None,
    match_result: dict[str, Any] | None = None,
    sender_work_email: str | None = None,
) -> dict[str, Any]:
    """Generate a personalized email using Qwen, with C2C Candidate Submission template for recruitment."""
    is_recruitment = "RECRUITER" in (email_type or "").upper() or "JOB" in (email_type or "").upper()
    if is_recruitment and candidate_json:
        return _build_candidate_submission_email(
            tone=tone,
            opportunity_context=opportunity_context,
            user_profile=user_profile,
            candidate_json=candidate_json,
            match_result=match_result,
            sender_work_email=sender_work_email,
        )

    prompt = build_email_generation_prompt(
        email_type=email_type,
        tone=tone,
        opportunity_context=opportunity_context,
        user_profile=user_profile,
    )
    try:
        result = call_qwen_json(prompt, GeneratedEmailSchema, temperature=0.3, max_retries=1)
        data = result.model_dump()
    except Exception:
        data = _deterministic_fallback_email(
            email_type=email_type,
            opportunity_context=opportunity_context,
            user_profile=user_profile,
        )

    signature = (user_profile.get("email_signature") or "").strip()
    if is_recruitment:
        job_title = (opportunity_context.get("job_title") or "").strip()
        post_url = (opportunity_context.get("post_url") or "").strip()
        if job_title and job_title.lower() not in data["body"].lower():
            data["body"] = f"Job Title: {job_title}\n\n{data['body']}"
        if post_url and post_url not in data["body"]:
            data["body"] = f"{data['body'].rstrip()}\n\nOriginal LinkedIn Job Post URL: {post_url}"
    if signature and signature not in data["body"]:
        data["body"] = f"{data['body'].rstrip()}\n\n{signature}"
    return data


def _deterministic_fallback_email(
    *,
    email_type: str,
    opportunity_context: dict[str, Any],
    user_profile: dict[str, Any],
) -> dict[str, Any]:
    recipient = opportunity_context.get("contact_name") or opportunity_context.get("recruiter_name") or "there"
    sender_name = user_profile.get("full_name") or "RecruitIQ User"
    sender_company = user_profile.get("company_name") or ""
    company_suffix = f" at {sender_company}" if sender_company else ""

    if "RECRUITER" in email_type or "JOB" in email_type:
        job_title = (opportunity_context.get("job_title") or "the open role").strip()
        post_url = (opportunity_context.get("post_url") or "").strip()
        url_section = f"\nOriginal LinkedIn Job Post URL: {post_url}\n" if post_url else ""
        subject = f"Regarding {job_title} opportunity"
        body = (
            f"Hello {recipient},\n\n"
            f"I saw your post regarding {job_title} and wanted to reach out to learn more about the requirement.\n"
            f"{url_section}\n"
            f"Best regards,\n{sender_name}{company_suffix}"
        )
    else:
        target_company = opportunity_context.get("business_name") or "your team"
        products = user_profile.get("products_services") or opportunity_context.get("products") or "our products"
        subject = f"Exploring collaboration with {target_company}"
        body = (
            f"Hello {recipient},\n\n"
            f"I came across {target_company} and wanted to connect regarding {products}.\n\n"
            f"Let me know if you would be open to a brief conversation.\n\n"
            f"Best regards,\n{sender_name}{company_suffix}"
        )

    return {
        "subject": subject,
        "body": body,
        "personalization_reason": "Generated from verified opportunity and sender profile context.",
        "confidence": 0.7,
    }
