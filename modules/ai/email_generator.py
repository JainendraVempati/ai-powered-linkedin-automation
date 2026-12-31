"""Qwen-powered email draft generator with deterministic fallback."""

from __future__ import annotations

import re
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


_STOPWORDS = {
    "in", "on", "of", "to", "at", "by", "as", "is", "an", "or", "be", "it", "we", "us",
    "no", "so", "do", "if", "up", "my", "me", "go", "am",
    "and", "the", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "will", "would", "can", "could", "should", "our", "your",
    "you", "their", "role", "position", "candidate", "looking", "seeking", "team",
    "work", "working", "experience", "years", "year", "strong", "skills", "skill",
    "must", "required", "preferred", "plus", "good", "excellent", "ability", "using",
    "build", "building", "develop", "developing", "support", "design", "manage",
    "management", "based", "including", "across", "within", "multiple", "related",
    "degree", "bachelor", "master", "computer", "science", "engineering", "senior",
    "junior", "mid", "level", "remote", "hybrid", "onsite", "contract", "c2c", "w2",
    "hiring", "developer", "engineer", "hands-on", "scalable", "systems", "solutions",
}


def _tokenize_keywords(text: str) -> set[str]:
    if not text:
        return set()
    raw_tokens = re.findall(r"[a-z0-9][a-z0-9+#./-]*", text.lower())
    tokens: set[str] = set()
    for tok in raw_tokens:
        clean = tok.strip(".,;:!?()[]{}\"'")
        if len(clean) >= 2 and clean not in _STOPWORDS:
            tokens.add(clean)
            if "/" in clean:
                for part in clean.split("/"):
                    if len(part) >= 2 and part not in _STOPWORDS:
                        tokens.add(part)
    return tokens


def _skill_appears_in_jd(skill: str, jd_lower: str, jd_tokens: set[str]) -> bool:
    s = (skill or "").strip().lower()
    if not s:
        return False
    if s in jd_tokens:
        return True
    if len(s) <= 2:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", jd_lower))
    pattern = rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])"
    return bool(re.search(pattern, jd_lower))


def _score_text_against_jd(text: str, jd_tokens: set[str], core_terms: set[str]) -> int:
    if not text:
        return 0
    item_tokens = _tokenize_keywords(text)
    if not item_tokens:
        return 0
    overlap = item_tokens & jd_tokens
    core_overlap = item_tokens & core_terms
    return len(overlap) + (2 * len(core_overlap))


def _analyze_job_candidate_alignment(
    *,
    opportunity_context: dict[str, Any],
    candidate_json: dict[str, Any],
    match_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score and filter verified candidate skills, roles, projects, and achievements by JD overlap."""
    prof = candidate_json.get("professional_profile") or {}
    match = match_result or {}

    jd_sections = [
        str(opportunity_context.get("job_title") or ""),
        str(opportunity_context.get("required_skills") or ""),
        str(opportunity_context.get("related_titles") or ""),
        str(opportunity_context.get("job_responsibilities") or ""),
        str(opportunity_context.get("eligibility_requirements") or ""),
        str(opportunity_context.get("summary") or ""),
        str(opportunity_context.get("original_content") or ""),
    ]
    jd_combined = "\n".join(part for part in jd_sections if part.strip())
    jd_lower = jd_combined.lower()
    jd_tokens = _tokenize_keywords(jd_combined)
    core_terms = _tokenize_keywords(
        f"{opportunity_context.get('job_title') or ''} {opportunity_context.get('required_skills') or ''}"
    )

    matching_skills = [str(s).strip() for s in (match.get("matching_skills") or []) if str(s).strip()]
    skill_categories = match.get("skill_categories") or match.get("skill_categories_json") or []

    langs_fw_all = [
        str(s).strip()
        for s in (prof.get("programming_languages") or []) + (prof.get("frameworks") or [])
        if str(s).strip()
    ]
    cloud_tools_all = [
        str(s).strip()
        for s in (prof.get("cloud_platforms") or []) + (prof.get("databases") or []) + (prof.get("tools") or [])
        if str(s).strip()
    ]
    other_skills_all = [str(s).strip() for s in (prof.get("other_skills") or []) if str(s).strip()]

    langs_fw_set = {s.lower() for s in langs_fw_all}
    cloud_tools_set = {s.lower() for s in cloud_tools_all}

    core_skills: list[str] = []
    cloud_tools: list[str] = []
    domain_exp_items: list[str] = []

    def _add_unique(target: list[str], value: str) -> None:
        val_low = value.lower()
        if val_low not in {x.lower() for x in target}:
            target.append(value)

    for cat in skill_categories:
        if not isinstance(cat, dict):
            continue
        cname = str(cat.get("category") or "").strip().lower()
        cskills = [str(s).strip() for s in (cat.get("skills") or []) if str(s).strip()]
        if not cskills:
            continue
        if "language" in cname or "framework" in cname or "core" in cname:
            for s in cskills:
                _add_unique(core_skills, s)
        elif "cloud" in cname or "database" in cname or "tool" in cname:
            for s in cskills:
                _add_unique(cloud_tools, s)
        else:
            for s in cskills:
                _add_unique(domain_exp_items, s)

    for sk in matching_skills:
        low = sk.lower()
        if low in langs_fw_set:
            _add_unique(core_skills, sk)
        elif low in cloud_tools_set:
            _add_unique(cloud_tools, sk)
        elif low not in {x.lower() for x in core_skills + cloud_tools}:
            _add_unique(domain_exp_items, sk)

    # Supplement strictly with verified resume skills explicitly mentioned in the JD
    for sk in langs_fw_all:
        if _skill_appears_in_jd(sk, jd_lower, jd_tokens):
            _add_unique(core_skills, sk)
    for sk in cloud_tools_all:
        if _skill_appears_in_jd(sk, jd_lower, jd_tokens):
            _add_unique(cloud_tools, sk)
    for sk in other_skills_all:
        if _skill_appears_in_jd(sk, jd_lower, jd_tokens) and sk.lower() not in {
            x.lower() for x in core_skills + cloud_tools
        }:
            _add_unique(domain_exp_items, sk)

    # Snapshot the strictly JD-matched skills BEFORE backfilling to minimum bucket counts.
    # This keeps project/experience/cert scoring and the intro line grounded in real JD overlap.
    jd_matched_core = list(core_skills)
    jd_matched_cloud = list(cloud_tools)
    matched_terms_for_scoring = core_terms | {s.lower() for s in (jd_matched_core + jd_matched_cloud + domain_exp_items)}

    # Count how frequently each technology appears across the candidate's roles & projects
    # so backfill always prioritizes the candidate's real, core technologies.
    usage_counts: dict[str, int] = {}
    project_and_role_techs: list[str] = []
    for emp in candidate_json.get("employment_history") or []:
        if not isinstance(emp, dict):
            continue
        for t in emp.get("technologies_used") or []:
            t_str = str(t).strip()
            if t_str:
                usage_counts[t_str.lower()] = usage_counts.get(t_str.lower(), 0) + 1
                project_and_role_techs.append(t_str)
    for proj in candidate_json.get("projects") or []:
        if not isinstance(proj, dict):
            continue
        for t in proj.get("technologies") or []:
            t_str = str(t).strip()
            if t_str:
                usage_counts[t_str.lower()] = usage_counts.get(t_str.lower(), 0) + 1
                project_and_role_techs.append(t_str)

    def _prioritize_by_usage(skills: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for s in skills:
            low = s.lower()
            if low not in seen:
                seen.add(low)
                unique.append(s)
        # Stable sort: skills used in projects/roles first (highest count first), then original resume order
        return sorted(unique, key=lambda s: usage_counts.get(s.lower(), 0), reverse=True)

    # Ensure each technical bucket lists at least 4 verified candidate technologies (when available),
    # keeping JD-matched skills first and supplementing with core technologies from projects/experience/profile.
    min_bucket_skills = 4

    if len(core_skills) < min_bucket_skills:
        for sk in _prioritize_by_usage(langs_fw_all):
            if len(core_skills) >= min_bucket_skills:
                break
            _add_unique(core_skills, sk)

    if len(cloud_tools) < min_bucket_skills:
        for sk in _prioritize_by_usage(cloud_tools_all):
            if len(cloud_tools) >= min_bucket_skills:
                break
            _add_unique(cloud_tools, sk)

    # If either bucket is still below minimum, draw remaining unique technologies from projects/roles
    used_across_buckets = {s.lower() for s in (core_skills + cloud_tools)}
    if len(cloud_tools) < min_bucket_skills:
        for sk in _prioritize_by_usage(project_and_role_techs):
            if len(cloud_tools) >= min_bucket_skills:
                break
            if sk.lower() not in used_across_buckets and sk.lower() not in langs_fw_set:
                _add_unique(cloud_tools, sk)
                used_across_buckets.add(sk.lower())

    if len(core_skills) < min_bucket_skills:
        for sk in _prioritize_by_usage(project_and_role_techs):
            if len(core_skills) >= min_bucket_skills:
                break
            if sk.lower() not in used_across_buckets and sk.lower() not in cloud_tools_set:
                _add_unique(core_skills, sk)
                used_across_buckets.add(sk.lower())

    # Rank and filter employment history highlights strictly by relevance to JD
    scored_roles: list[tuple[int, str]] = []
    for emp in candidate_json.get("employment_history") or []:
        if not isinstance(emp, dict):
            continue
        title = str(emp.get("job_title") or emp.get("role") or "").strip()
        company = str(emp.get("company") or emp.get("employer") or "").strip()
        duration = str(emp.get("duration") or emp.get("dates") or "").strip()
        header = " | ".join(p for p in [title, company, duration] if p)
        resp_items = [str(r).strip() for r in (emp.get("responsibilities") or []) if str(r).strip()]
        tech_used = [str(t).strip() for t in (emp.get("technologies_used") or []) if str(t).strip()]

        matched_resps: list[tuple[int, str]] = []
        for r in resp_items:
            sc = _score_text_against_jd(r, jd_tokens, matched_terms_for_scoring)
            if sc > 0:
                matched_resps.append((sc, r))
        matched_resps.sort(key=lambda x: x[0], reverse=True)

        matched_tech = [t for t in tech_used if _skill_appears_in_jd(t, jd_lower, jd_tokens)]
        role_score = _score_text_against_jd(
            f"{title} {' '.join(tech_used)} {' '.join(resp_items)}",
            jd_tokens,
            matched_terms_for_scoring,
        )
        if role_score <= 0 and not matched_resps and not matched_tech:
            continue

        parts: list[str] = []
        if header:
            parts.append(header)
        if matched_resps:
            parts.append(matched_resps[0][1])
        elif resp_items:
            parts.append(resp_items[0])
        if matched_tech:
            parts.append(f"Relevant Stack: {', '.join(matched_tech[:6])}")
        line = " — ".join(parts)
        if line:
            scored_roles.append((role_score + (2 if matched_resps else 0), line))
    scored_roles.sort(key=lambda x: x[0], reverse=True)

    # Rank and filter projects strictly by JD relevance
    scored_projects: list[tuple[int, str]] = []
    for proj in candidate_json.get("projects") or []:
        if not isinstance(proj, dict):
            continue
        pname = str(proj.get("project_name") or proj.get("name") or "").strip()
        pdesc = str(proj.get("description") or "").strip()
        ptech = [str(t).strip() for t in (proj.get("technologies") or []) if str(t).strip()]
        matched_ptech = [t for t in ptech if _skill_appears_in_jd(t, jd_lower, jd_tokens)]
        pscore = _score_text_against_jd(
            f"{pname} {pdesc} {' '.join(ptech)}",
            jd_tokens,
            matched_terms_for_scoring,
        )
        if pscore <= 0 and not matched_ptech:
            continue
        detail = pdesc[:180].rstrip(".") + ("." if pdesc else "")
        stack_note = f" ({', '.join(matched_ptech[:5])})" if matched_ptech else ""
        label = f"Project – {pname}{stack_note}" if pname else f"Project{stack_note}"
        scored_projects.append((pscore, f"{label}: {detail}" if detail else label))
    scored_projects.sort(key=lambda x: x[0], reverse=True)

    # Rank relevant achievements
    scored_achievements: list[tuple[int, str]] = []
    for ach in prof.get("key_achievements") or []:
        ach_str = str(ach).strip()
        if not ach_str:
            continue
        sc = _score_text_against_jd(ach_str, jd_tokens, matched_terms_for_scoring)
        if sc > 0:
            scored_achievements.append((sc, ach_str))
    scored_achievements.sort(key=lambda x: x[0], reverse=True)

    # Matching certifications / relevant education
    relevant_certs: list[str] = []
    for cert in candidate_json.get("certifications") or []:
        c_str = str(cert).strip()
        if c_str and _score_text_against_jd(c_str, jd_tokens, matched_terms_for_scoring) > 0:
            relevant_certs.append(c_str)

    highlights: list[str] = []
    for _, role_line in scored_roles[:2]:
        highlights.append(f"Relevant Experience – {role_line}")
    for _, proj_line in scored_projects[:2]:
        highlights.append(proj_line)
    for _, ach_line in scored_achievements[:2]:
        highlights.append(f"Achievement – {ach_line}")
    if relevant_certs:
        highlights.append(f"Relevant Certifications: {', '.join(relevant_certs[:3])}")

    return {
        "core_skills": core_skills,
        "cloud_tools": cloud_tools,
        "domain_exp_items": domain_exp_items,
        "highlights": highlights,
        "jd_matched_skills": jd_matched_core + jd_matched_cloud,
    }


def _build_candidate_submission_email(
    *,
    tone: str,
    opportunity_context: dict[str, Any],
    user_profile: dict[str, Any],
    candidate_json: dict[str, Any],
    match_result: dict[str, Any] | None = None,
    sender_work_email: str | None = None,
) -> dict[str, Any]:
    """Build a personalized, scannable C2C Candidate Submission email from verified resume & JD alignment."""
    cand = candidate_json.get("candidate") or {}
    prof = candidate_json.get("professional_profile") or {}
    exp_a = candidate_json.get("experience_analysis") or {}
    match = match_result or {}

    job_title = (opportunity_context.get("job_title") or "Open Requirement").strip()
    company_name = (opportunity_context.get("company_name") or "").strip()
    location_ctx = (opportunity_context.get("location") or "").strip()
    work_mode = (opportunity_context.get("work_mode") or "").strip()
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
    raw_profile_url = (opportunity_context.get("linkedin_profile_url") or "").strip()
    profile_url = raw_profile_url if raw_profile_url and not raw_profile_url.startswith("[") else ""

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

    alignment = _analyze_job_candidate_alignment(
        opportunity_context=opportunity_context,
        candidate_json=candidate_json,
        match_result=match_result,
    )
    core_skills = alignment["core_skills"]
    cloud_tools = alignment["cloud_tools"]
    domain_exp_items = alignment["domain_exp_items"]
    highlights = alignment["highlights"]

    core_skills_text = ", ".join(core_skills) if core_skills else "Aligned with role requirements (see attached resume)"
    cloud_tools_text = ", ".join(cloud_tools) if cloud_tools else "Aligned with role tooling requirements (see attached resume)"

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
            relevant_exp_summary = f"{cand_exp} of verified hands-on experience"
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

    role_context_bits = [job_title]
    if company_name:
        role_context_bits.append(f"at {company_name}")
    loc_bits = [x for x in [work_mode, location_ctx] if x and x.lower() not in {"not specified", "n/a"}]
    role_phrase = " ".join(role_context_bits) + (f" ({', '.join(loc_bits)})" if loc_bits else "")

    unique_focus: list[str] = []
    seen_focus: set[str] = set()
    for sk in alignment.get("jd_matched_skills", []) + core_skills + cloud_tools:
        low = sk.lower()
        if low not in seen_focus:
            seen_focus.add(low)
            unique_focus.append(sk)
    top_focus = ", ".join(unique_focus[:4])
    if top_focus:
        intro_line = (
            f"I reviewed your {role_phrase} opening and am pleased to present {cand_name} ({cand_exp} experience), "
            f"whose background in {top_focus} directly aligns with your technical requirements."
        )
    else:
        intro_line = (
            f"I reviewed your {role_phrase} opening and am pleased to share {cand_name}'s profile "
            f"({cand_exp} experience) for your consideration."
        )

    recruiter_contact_lines = [
        "Recruiter Contact Information:",
        f"• Recruiter Name: {recruiter_name}",
    ]
    if recruiter_email:
        recruiter_contact_lines.append(f"• Recruiter Email: {recruiter_email}")
    if recruiter_phone:
        recruiter_contact_lines.append(f"• Recruiter Phone: {recruiter_phone}")
    if company_name:
        recruiter_contact_lines.append(f"• Company: {company_name}")

    body_parts = [
        f"Dear {recruiter_name},",
        "",
        intro_line,
        "",
        "ROLE-ALIGNED TECHNICAL SUMMARY:",
        f"• Core Languages & Frameworks: {core_skills_text}",
        f"• Cloud, Databases & Tools: {cloud_tools_text}",
        f"• Domain & Additional Relevant Experience: {relevant_exp_summary}",
    ]

    if highlights:
        body_parts.extend([
            "",
            "KEY MATCHING EXPERIENCE & PROJECT HIGHLIGHTS:",
            *[f"• {h}" for h in highlights],
        ])

    body_parts.extend([
        "",
        "Please find the candidate's verified submission details below for your review:",
        "",
        "CANDIDATE SUBMISSION DETAILS:",
        f"• Full Name: {cand_name}",
        f"• Email Address: {cand_email}",
        f"• Phone: {cand_phone}",
        f"• LinkedIn: {cand_linkedin}",
        f"• Current Location: {cand_location}",
        f"• Open to Relocate: {cand_relocate}",
        f"• Work Authorization: {cand_auth}",
        f"• Availability: {cand_avail}",
        f"• Total Experience: {cand_exp}",
        "",
        "JOB DESCRIPTION:",
        original_jd,
        "",
        *recruiter_contact_lines,
    ])

    if post_url:
        body_parts.extend([
            "",
            "Original LinkedIn Job Post URL:",
            post_url,
        ])
    elif profile_url:
        body_parts.extend([
            "",
            "LinkedIn Author Profile URL:",
            profile_url,
        ])

    body_parts.extend([
        "",
        "The candidate's updated resume is attached for your immediate review, and they are available for interviews at your earliest convenience.",
        "",
        "Thank you for your time and consideration. Please let me know if you need any additional details or would like to coordinate next steps.",
        "",
        *sig_lines,
    ])

    return {
        "subject": subject,
        "body": "\n".join(body_parts),
        "personalization_reason": match.get("match_rationale") or "Generated from verified candidate resume alignment with the extracted LinkedIn job requirements.",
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
        profile_url = (opportunity_context.get("linkedin_profile_url") or "").strip()
        if job_title and job_title.lower() not in data["body"].lower():
            data["body"] = f"Job Title: {job_title}\n\n{data['body']}"
        if post_url and post_url not in data["body"]:
            data["body"] = f"{data['body'].rstrip()}\n\nOriginal LinkedIn Job Post URL: {post_url}"
        elif profile_url and profile_url not in data["body"]:
            data["body"] = f"{data['body'].rstrip()}\n\nLinkedIn Author Profile URL: {profile_url}"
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
        profile_url = (opportunity_context.get("linkedin_profile_url") or "").strip()
        if post_url:
            url_section = f"\nOriginal LinkedIn Job Post URL: {post_url}\n"
        elif profile_url:
            url_section = f"\nLinkedIn Author Profile URL: {profile_url}\n"
        else:
            url_section = ""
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
