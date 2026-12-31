"""User-scoped email outreach, approval, idempotent sending, replies, and follow-ups."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from modules.ai.email_generator import generate_personalized_email
from modules.ai.followup_generator import generate_followup_draft
from modules.ai.reply_classifier import classify_reply
from modules.auth.profile_manager import get_user_with_profile
from modules.database_manager import clean_text, extract_email_list
from modules.email.gmail_service import (
    GmailAuthError,
    GmailSMTPConnectionError,
    GmailSendingLimitError,
    fetch_thread_messages,
    get_mandatory_bcc_emails,
    get_smtp_config,
    is_smtp_configured,
    parse_gmail_message,
    refresh_access_token,
    send_gmail_message,
    send_gmail_smtp,
)
from modules.email.token_crypto import decrypt_credentials, encrypt_credentials

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_TEXT_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_TEXT_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-]+")
ATTACHMENTS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "email_attachments"
MAX_ATTACHMENT_BYTES = 15 * 1024 * 1024  # 15 MB per file
MAX_DRAFT_TOTAL_BYTES = 25 * 1024 * 1024  # 25 MB total per draft (Gmail limit)


def _is_valid_email(value: str | None) -> bool:
    return bool(value and _EMAIL_RE.match(value.strip()))


def _first_valid_email(raw: Any) -> str | None:
    for item in extract_email_list(raw):
        if _is_valid_email(item):
            return item
    if isinstance(raw, str):
        for match in _TEXT_EMAIL_RE.findall(raw):
            if _is_valid_email(match):
                return match.lower()
    return None


def _first_phone(raw: Any, fallback_text: str | None = None) -> str | None:
    if raw is not None:
        if isinstance(raw, str) and raw.strip().startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list) and parsed:
                    for item in parsed:
                        s = clean_text(item)
                        if s:
                            return s
            except json.JSONDecodeError:
                pass
        elif isinstance(raw, list):
            for item in raw:
                s = clean_text(item)
                if s:
                    return s
        else:
            s = clean_text(raw)
            if s:
                return s
    if fallback_text:
        m = _TEXT_PHONE_RE.search(fallback_text)
        if m:
            return m.group(0).strip()
    return None


def extract_opportunity_contact(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    activity_type: str,
    activity_id: int,
) -> dict[str, Any]:
    """Retrieve verified contact and opportunity context for a user-owned activity."""
    kind = activity_type.strip().upper()
    if kind == "JOB":
        row = conn.execute(
            """SELECT a.activity_id, a.job_id, j.job_title, j.company_name, j.required_skills,
                      j.related_titles, j.location, j.country, j.employment_type, j.work_mode, j.contract_type,
                      j.experience, j.rate_or_salary, j.job_responsibilities, j.eligibility_requirements,
                      j.summary,
                      r.recruiter_name, r.recruiter_company, r.recruiter_email, r.recruiter_phone,
                      (SELECT ps.original_content FROM post_sources ps
                       WHERE ps.job_id = j.id ORDER BY ps.id DESC LIMIT 1) AS original_content,
                      (SELECT ps.source_email_addresses FROM post_sources ps
                       WHERE ps.job_id = j.id ORDER BY ps.id DESC LIMIT 1) AS source_email_addresses,
                      (SELECT ps.post_url FROM post_sources ps
                       WHERE ps.job_id = j.id AND ps.post_url IS NOT NULL AND TRIM(ps.post_url) != ''
                       ORDER BY ps.id DESC LIMIT 1) AS post_url,
                      (SELECT ps.activity_urn FROM post_sources ps
                       WHERE ps.job_id = j.id AND ps.activity_urn IS NOT NULL AND TRIM(ps.activity_urn) != ''
                       ORDER BY ps.id DESC LIMIT 1) AS activity_urn,
                      (SELECT ps.linkedin_profile_url FROM post_sources ps
                       WHERE ps.job_id = j.id AND ps.linkedin_profile_url IS NOT NULL AND TRIM(ps.linkedin_profile_url) != ''
                       ORDER BY ps.id DESC LIMIT 1) AS linkedin_profile_url
               FROM user_job_activity a
               JOIN job_requirements j ON j.id = a.job_id
               LEFT JOIN job_recruiter_contacts jrc ON jrc.job_id = j.id
               LEFT JOIN recruiters r ON r.id = jrc.recruiter_id
               WHERE a.activity_id = ? AND a.user_id = ?
               LIMIT 1""",
            (activity_id, user_id),
        ).fetchone()
        if not row:
            raise LookupError("Job activity not found")
        orig_content = row["original_content"] or ""
        email = (
            _first_valid_email(row["recruiter_email"])
            or _first_valid_email(row["source_email_addresses"])
            or _first_valid_email(orig_content)
        )
        phone = _first_phone(row["recruiter_phone"], orig_content)
        raw_post_url = (row["post_url"] or "").strip()
        raw_urn = (row["activity_urn"] or "").strip()
        resolved_post_url = None
        if raw_post_url and "/in/" not in raw_post_url.lower() and "/company/" not in raw_post_url.lower() and any(
            tok in raw_post_url.lower() for tok in ("/feed/update/", "/posts/", "/pulse/", "urn:li:")
        ):
            resolved_post_url = raw_post_url
        elif raw_urn and raw_urn.lower().startswith("urn:li:"):
            resolved_post_url = f"https://www.linkedin.com/feed/update/{raw_urn}/"
        raw_profile_url = (row["linkedin_profile_url"] or "").strip()
        resolved_profile_url = raw_profile_url if raw_profile_url and "linkedin.com/" in raw_profile_url.lower() else None
        return {
            "activity_id": row["activity_id"],
            "job_id": row["job_id"],
            "activity_type": "JOB",
            "recipient_email": email,
            "recipient_name": row["recruiter_name"],
            "contact_status": "READY" if email else "MISSING_EMAIL",
            "context": {
                "job_id": row["job_id"],
                "job_title": row["job_title"],
                "company_name": row["company_name"] or row["recruiter_company"],
                "recruiter_name": row["recruiter_name"],
                "recruiter_email": email,
                "recruiter_phone": phone,
                "required_skills": row["required_skills"],
                "related_titles": row["related_titles"],
                "location": row["location"],
                "country": row["country"],
                "employment_type": row["employment_type"],
                "work_mode": row["work_mode"],
                "contract_type": row["contract_type"],
                "experience": row["experience"],
                "rate_or_salary": row["rate_or_salary"],
                "job_responsibilities": row["job_responsibilities"],
                "eligibility_requirements": row["eligibility_requirements"],
                "summary": row["summary"],
                "original_content": row["original_content"],
                "post_url": resolved_post_url,
                "activity_urn": raw_urn or None,
                "linkedin_profile_url": resolved_profile_url,
            },
        }

    if kind == "LEAD":
        row = conn.execute(
            """SELECT a.activity_id, a.business_lead_id, b.business_name, b.business_category,
                      b.business_role, b.products, b.location, b.country, b.website,
                      b.evidence_quote, b.summary,
                      c.contact_name, c.designation, c.contact_email
               FROM user_lead_activity a
               JOIN business_leads b ON b.id = a.business_lead_id
               LEFT JOIN business_lead_contacts blc ON blc.business_lead_id = b.id
               LEFT JOIN business_contacts c ON c.id = blc.contact_id
               WHERE a.activity_id = ? AND a.user_id = ?
               LIMIT 1""",
            (activity_id, user_id),
        ).fetchone()
        if not row:
            raise LookupError("Lead activity not found")
        email = _first_valid_email(row["contact_email"])
        return {
            "activity_id": row["activity_id"],
            "business_lead_id": row["business_lead_id"],
            "activity_type": "LEAD",
            "recipient_email": email,
            "recipient_name": row["contact_name"],
            "contact_status": "READY" if email else "MISSING_EMAIL",
            "context": {
                "business_name": row["business_name"],
                "contact_name": row["contact_name"],
                "designation": row["designation"],
                "industry": row["business_category"],
                "business_role": row["business_role"],
                "products": row["products"],
                "location": row["location"],
                "country": row["country"],
                "website": row["website"],
                "evidence_quote": row["evidence_quote"],
                "summary": row["summary"],
            },
        }

    raise ValueError(f"Unsupported activity_type: {activity_type}")


def generate_drafts(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    activity_type: str,
    activity_ids: list[int],
    email_type: str = "B2B_BUYER_OUTREACH",
    tone: str | None = None,
) -> dict[str, Any]:
    """Generate personalized drafts for one or more user-owned activities."""
    profile = get_user_with_profile(conn, user_id) or {}
    chosen_tone = tone or profile.get("preferred_tone") or "professional"
    kind = activity_type.strip().upper()
    effective_email_type = (
        "JOB_APPLICATION_OUTREACH"
        if kind == "JOB" and email_type == "B2B_BUYER_OUTREACH"
        else email_type
    )

    created_drafts: list[dict[str, Any]] = []
    missing_email: list[dict[str, Any]] = []

    resume_data = None
    resume_storage_path = None
    sender_work_email = None
    mandatory_bcc = get_mandatory_bcc_emails() if kind == "JOB" else []

    if kind == "JOB":
        from modules.services.resume_service import get_user_resume

        resume_data = get_user_resume(conn, user_id)
        if resume_data:
            raw_res_row = conn.execute(
                "SELECT storage_path FROM user_resumes WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if raw_res_row and raw_res_row["storage_path"]:
                resume_storage_path = raw_res_row["storage_path"]
        acct_row = conn.execute(
            "SELECT email_address FROM user_email_accounts WHERE user_id = ? AND connection_status = 'CONNECTED' ORDER BY account_id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        if is_smtp_configured():
            sender_work_email = os.environ.get("SMTP_EMAIL", "").strip()
        elif acct_row:
            sender_work_email = acct_row["email_address"]

    for act_id in activity_ids:
        info = extract_opportunity_contact(
            conn, user_id=user_id, activity_type=kind, activity_id=act_id
        )
        if info["contact_status"] == "MISSING_EMAIL":
            if kind == "JOB":
                from modules.database_manager import mark_search_history_post_draft_failed

                mark_search_history_post_draft_failed(
                    conn,
                    user_id=user_id,
                    job_id=info.get("job_id"),
                    error_message="Missing recruiter email address; draft was not created.",
                )
            elif kind == "LEAD":
                from modules.database_manager import mark_search_history_post_draft_failed

                mark_search_history_post_draft_failed(
                    conn,
                    user_id=user_id,
                    business_lead_id=info.get("business_lead_id"),
                    error_message="Missing contact email address; draft was not created.",
                )
            missing_email.append(
                {
                    "activity_id": act_id,
                    "activity_type": kind,
                    "status": "MISSING_EMAIL",
                    "name": info["context"].get("business_name") or info["context"].get("job_title"),
                }
            )
            continue

        cand_json = resume_data.get("candidate_json") if resume_data else None
        match_row_id = None
        match_result = None
        if kind == "JOB" and cand_json:
            job_id = info["job_id"]
            existing_match = conn.execute(
                "SELECT * FROM candidate_job_matches WHERE user_id = ? AND job_id = ?",
                (user_id, job_id),
            ).fetchone()
            if existing_match:
                match_row_id = existing_match["match_id"]
                match_result = dict(existing_match)
                for jkey in ("matching_skills", "missing_mandatory_skills", "additional_relevant_skills", "skill_categories_json"):
                    if isinstance(match_result.get(jkey), str):
                        try:
                            match_result[jkey] = json.loads(match_result[jkey])
                        except ValueError:
                            pass
            else:
                from modules.services.resume_service import evaluate_candidate_job_match

                match_result = evaluate_candidate_job_match(cand_json, info["context"], use_ai=False)

        gen_kwargs: dict[str, Any] = {
            "email_type": effective_email_type,
            "tone": chosen_tone,
            "opportunity_context": info["context"],
            "user_profile": profile,
        }
        if cand_json:
            gen_kwargs["candidate_json"] = cand_json
            gen_kwargs["match_result"] = match_result
            if sender_work_email:
                gen_kwargs["sender_work_email"] = sender_work_email

        generated = generate_personalized_email(**gen_kwargs)
        job_act_id = act_id if kind == "JOB" else None
        lead_act_id = act_id if kind == "LEAD" else None
        cur = conn.execute(
            """INSERT INTO email_drafts
            (user_id, activity_type, job_activity_id, lead_activity_id,
             recipient_email, recipient_name, email_type, subject, body, status, draft_stage,
             resume_id, match_id, bcc_emails)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'DRAFT', 'GENERATED', ?, ?, ?)""",
            (
                user_id,
                kind,
                job_act_id,
                lead_act_id,
                info["recipient_email"],
                info["recipient_name"],
                effective_email_type,
                generated["subject"],
                generated["body"],
                resume_data.get("resume_id") if resume_data else None,
                match_row_id,
                json.dumps(mandatory_bcc) if mandatory_bcc else None,
            ),
        )
        draft_id = int(cur.lastrowid)

        # Auto-attach the candidate's uploaded resume for JOB drafts
        if kind == "JOB" and resume_data and resume_storage_path:
            rpath = Path(resume_storage_path)
            if rpath.exists() and rpath.is_file():
                attach_filename = resume_data.get("filename") or rpath.name
                if rpath.suffix.lower() == ".pdf":
                    cand_full = ((cand_json or {}).get("candidate") or {}).get("full_name") or resume_data.get("full_name") or ""
                    clean_cand = _sanitize_filename(str(cand_full).strip().title().replace(" ", "_")) if cand_full else ""
                    if clean_cand and clean_cand != "attachment":
                        attach_filename = f"{clean_cand}_Resume.pdf"
                    elif attach_filename.lower().endswith(".docx.pdf"):
                        attach_filename = attach_filename[:-9] + ".pdf"
                try:
                    add_draft_attachment(
                        conn,
                        user_id=user_id,
                        draft_id=draft_id,
                        filename=attach_filename,
                        content_type=resume_data.get("content_type"),
                        data_bytes=rpath.read_bytes(),
                        attachment_kind="FILE",
                    )
                except Exception:
                    pass

        if kind == "JOB":
            conn.execute(
                "UPDATE user_job_activity SET status = 'DRAFTED', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ? AND user_id = ?",
                (act_id, user_id),
            )
            from modules.database_manager import mark_search_history_post_drafted

            mark_search_history_post_drafted(
                conn,
                user_id=user_id,
                job_id=info["job_id"],
                draft_id=draft_id,
            )
        else:
            conn.execute(
                "UPDATE user_lead_activity SET status = 'DRAFTED', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ? AND user_id = ?",
                (act_id, user_id),
            )
            from modules.database_manager import mark_search_history_post_drafted

            mark_search_history_post_drafted(
                conn,
                user_id=user_id,
                business_lead_id=info.get("business_lead_id"),
                draft_id=draft_id,
            )
        draft_row = conn.execute("SELECT * FROM email_drafts WHERE draft_id = ?", (draft_id,)).fetchone()
        created_drafts.append(dict(draft_row))

    return {"drafts": created_drafts, "missing_email": missing_email}


def list_drafts(conn: sqlite3.Connection, user_id: int, status: str | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM email_drafts WHERE user_id = ?"
    params: list[Any] = [user_id]
    if status and status.upper() != "ALL":
        sql += " AND status = ?"
        params.append(status.strip().upper())
    sql += " ORDER BY draft_id DESC"
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "attachment").name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned[:120] or "attachment"


def list_draft_attachments(conn: sqlite3.Connection, user_id: int, draft_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT attachment_id, user_id, draft_id, filename, content_type, file_size, attachment_kind, created_at
        FROM email_draft_attachments
        WHERE user_id = ? AND draft_id = ?
        ORDER BY attachment_id ASC""",
        (user_id, draft_id),
    ).fetchall()
    return [dict(r) for r in rows]


def add_draft_attachment(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    draft_id: int,
    filename: str,
    content_type: str | None = None,
    data_bytes: bytes,
    attachment_kind: str = "FILE",
) -> dict[str, Any]:
    """Attach an image, PDF, doc, or other file to a user's unsent email draft."""
    draft_row = conn.execute(
        "SELECT draft_id, status FROM email_drafts WHERE draft_id = ? AND user_id = ?",
        (draft_id, user_id),
    ).fetchone()
    if not draft_row:
        raise LookupError("Email draft not found")
    if draft_row["status"] == "SENT":
        raise ValueError("Cannot add attachments to a draft that has already been sent.")
    if not data_bytes:
        raise ValueError("Attachment file is empty.")
    if len(data_bytes) > MAX_ATTACHMENT_BYTES:
        raise ValueError("File exceeds the 15 MB per-attachment limit.")

    current_total = int(
        conn.execute(
            "SELECT COALESCE(SUM(file_size), 0) FROM email_draft_attachments WHERE user_id = ? AND draft_id = ?",
            (user_id, draft_id),
        ).fetchone()[0]
    )
    if current_total + len(data_bytes) > MAX_DRAFT_TOTAL_BYTES:
        raise ValueError("Total attachments exceed the 25 MB per-email limit.")

    safe_name = _sanitize_filename(filename)
    resolved_ct = (content_type or "").split(";", 1)[0].strip()
    if not resolved_ct or "/" not in resolved_ct:
        guessed, _ = mimetypes.guess_type(safe_name)
        resolved_ct = (guessed or "application/octet-stream").split(";", 1)[0].strip()

    kind = (attachment_kind or "FILE").strip().upper()
    if kind not in {"IMAGE", "FILE"}:
        kind = "IMAGE" if resolved_ct.lower().startswith("image/") else "FILE"
    if resolved_ct.lower().startswith("image/"):
        kind = "IMAGE"

    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_name = f"u{user_id}_d{draft_id}_{uuid.uuid4().hex}_{safe_name}"
    dest = ATTACHMENTS_DIR / disk_name
    dest.write_bytes(data_bytes)

    cur = conn.execute(
        """INSERT INTO email_draft_attachments
        (user_id, draft_id, filename, content_type, file_size, attachment_kind, storage_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (user_id, draft_id, safe_name, resolved_ct, len(data_bytes), kind, str(dest)),
    )
    att_id = int(cur.lastrowid)
    row = conn.execute(
        """SELECT attachment_id, user_id, draft_id, filename, content_type, file_size, attachment_kind, created_at
        FROM email_draft_attachments WHERE attachment_id = ?""",
        (att_id,),
    ).fetchone()
    return dict(row)


def delete_draft_attachment(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    draft_id: int,
    attachment_id: int,
) -> bool:
    draft_row = conn.execute(
        "SELECT draft_id, status FROM email_drafts WHERE draft_id = ? AND user_id = ?",
        (draft_id, user_id),
    ).fetchone()
    if not draft_row:
        raise LookupError("Email draft not found")
    if draft_row["status"] == "SENT":
        raise ValueError("Cannot remove attachments from a draft that has already been sent.")

    row = conn.execute(
        "SELECT storage_path FROM email_draft_attachments WHERE attachment_id = ? AND draft_id = ? AND user_id = ?",
        (attachment_id, draft_id, user_id),
    ).fetchone()
    if not row:
        return False

    conn.execute(
        """UPDATE email_drafts
        SET customized_resume_attachment_id = NULL, updated_at = CURRENT_TIMESTAMP
        WHERE draft_id = ? AND user_id = ? AND customized_resume_attachment_id = ?""",
        (draft_id, user_id, attachment_id),
    )
    conn.execute(
        "DELETE FROM email_draft_attachments WHERE attachment_id = ? AND draft_id = ? AND user_id = ?",
        (attachment_id, draft_id, user_id),
    )
    try:
        p = Path(row["storage_path"])
        if p.exists():
            p.unlink()
    except OSError:
        pass
    return True


def _load_draft_attachment_payloads(conn: sqlite3.Connection, user_id: int, draft_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT filename, content_type, storage_path
        FROM email_draft_attachments
        WHERE user_id = ? AND draft_id = ?
        ORDER BY attachment_id ASC""",
        (user_id, draft_id),
    ).fetchall()
    payloads: list[dict[str, Any]] = []
    for r in rows:
        p = Path(r["storage_path"])
        if p.exists():
            payloads.append(
                {
                    "filename": r["filename"],
                    "content_type": r["content_type"],
                    "data": p.read_bytes(),
                }
            )
    return payloads


def get_draft(conn: sqlite3.Connection, user_id: int, draft_id: int) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM email_drafts WHERE draft_id = ? AND user_id = ?",
        (draft_id, user_id),
    ).fetchone()
    if not row:
        raise LookupError("Email draft not found")
    data = dict(row)
    data["attachments"] = list_draft_attachments(conn, user_id, draft_id)
    return data


def _resolve_draft_bcc(draft: dict[str, Any]) -> list[str]:
    draft_bcc: list[str] = []
    raw_draft_bcc = draft.get("bcc_emails")
    if isinstance(raw_draft_bcc, str) and raw_draft_bcc.strip():
        try:
            parsed_bcc = json.loads(raw_draft_bcc)
            if isinstance(parsed_bcc, list):
                draft_bcc = [str(e).strip() for e in parsed_bcc if _is_valid_email(str(e))]
        except ValueError:
            pass
    elif isinstance(raw_draft_bcc, list):
        draft_bcc = [str(e).strip() for e in raw_draft_bcc if _is_valid_email(str(e))]

    recipient = (draft.get("recipient_email") or "").strip().lower()
    env_bcc = get_mandatory_bcc_emails() if draft.get("activity_type") == "JOB" else []
    resolved_bcc: list[str] = []
    seen_bcc: set[str] = set()
    for addr in env_bcc + draft_bcc:
        low = addr.lower()
        if low != recipient and low not in seen_bcc:
            seen_bcc.add(low)
            resolved_bcc.append(addr)
    return resolved_bcc


def get_draft_preview(conn: sqlite3.Connection, user_id: int, draft_id: int) -> dict[str, Any]:
    """Build a complete pre-send preview with validation status for user review and approval."""
    draft = get_draft(conn, user_id, draft_id)
    recipient = (draft.get("recipient_email") or "").strip()
    bcc_emails = _resolve_draft_bcc(draft)
    attachments = draft.get("attachments") or []
    attachment_filenames = [str(a.get("filename") or "") for a in attachments if a.get("filename")]

    # Verify attachment files exist on disk
    disk_payloads = _load_draft_attachment_payloads(conn, user_id, draft_id)

    candidate_info: dict[str, Any] = {}
    original_job_description = ""
    linkedin_job_url = ""
    recruiter_name = (draft.get("recipient_name") or "").strip() or "Hiring Manager"

    if draft.get("activity_type") == "JOB":
        if draft.get("job_activity_id"):
            try:
                opp = extract_opportunity_contact(
                    conn,
                    user_id=user_id,
                    activity_type="JOB",
                    activity_id=int(draft["job_activity_id"]),
                )
                ctx = opp.get("context") or {}
                original_job_description = str(ctx.get("original_content") or ctx.get("summary") or "").strip()
                linkedin_job_url = str(ctx.get("post_url") or ctx.get("linkedin_profile_url") or "").strip()
                if ctx.get("recruiter_name"):
                    recruiter_name = str(ctx["recruiter_name"]).strip()
            except LookupError:
                pass
        from modules.services.resume_service import get_user_resume

        res = get_user_resume(conn, user_id)
        if res:
            cj = res.get("candidate_json") or {}
            cand = cj.get("candidate") or {}
            candidate_info = {
                "full_name": cand.get("full_name") or res.get("full_name"),
                "email": cand.get("email") or res.get("email"),
                "phone": cand.get("phone") or res.get("phone"),
                "linkedin_url": cand.get("linkedin_url") or res.get("linkedin_url"),
                "current_location": cand.get("current_location") or res.get("location"),
                "relocation_preference": cand.get("relocation_preference") or res.get("relocation_preference"),
                "work_authorization": cand.get("work_authorization") or res.get("work_authorization"),
                "availability": cand.get("availability") or res.get("availability"),
                "total_experience": cand.get("total_experience") or res.get("total_experience_years"),
            }

    validation_errors: list[str] = []
    if not _is_valid_email(recipient):
        validation_errors.append("Recruiter email address is missing or invalid.")
    if draft.get("activity_type") == "JOB":
        if len(bcc_emails) < 2:
            validation_errors.append(
                "Two mandatory BCC email addresses (BCC_EMAIL_1 and BCC_EMAIL_2) must be configured."
            )
        if not disk_payloads:
            validation_errors.append("Candidate resume PDF attachment is missing or not found on disk.")

    return {
        "draft_id": draft["draft_id"],
        "status": draft["status"],
        "draft_stage": draft.get("draft_stage"),
        "activity_type": draft.get("activity_type"),
        "recruiter_name": recruiter_name,
        "recruiter_email": recipient,
        "bcc_emails": bcc_emails,
        "subject": draft.get("subject") or "",
        "body": draft.get("body") or "",
        "candidate_info": candidate_info,
        "original_job_description": original_job_description,
        "linkedin_job_url": linkedin_job_url,
        "attachment_filenames": attachment_filenames,
        "validation_errors": validation_errors,
        "ready_to_send": len(validation_errors) == 0,
    }


def update_draft(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    draft_id: int,
    recipient_email: str | None = None,
    subject: str | None = None,
    body: str | None = None,
) -> dict[str, Any]:
    draft = get_draft(conn, user_id, draft_id)
    if draft["status"] == "SENT":
        raise ValueError("Cannot edit a draft that has already been sent.")
    new_email = clean_text(recipient_email) if recipient_email is not None else draft["recipient_email"]
    if new_email and not _is_valid_email(new_email):
        raise ValueError("Invalid recipient email address.")
    new_subject = subject if subject is not None else draft["subject"]
    new_body = body if body is not None else draft["body"]
    conn.execute(
        """UPDATE email_drafts SET
            recipient_email = ?,
            subject = ?,
            body = ?,
            status = 'DRAFT',
            draft_stage = 'EDITED',
            updated_at = CURRENT_TIMESTAMP
        WHERE draft_id = ? AND user_id = ?""",
        (new_email, new_subject, new_body, draft_id, user_id),
    )
    return get_draft(conn, user_id, draft_id)


def approve_draft(conn: sqlite3.Connection, user_id: int, draft_id: int) -> dict[str, Any]:
    draft = get_draft(conn, user_id, draft_id)
    if draft["status"] == "SENT":
        raise ValueError("Draft is already sent.")
    if not _is_valid_email(draft.get("recipient_email")):
        raise ValueError("A valid recipient_email is required before approval.")
    conn.execute(
        """UPDATE email_drafts SET
            status = 'APPROVED',
            draft_stage = 'APPROVED',
            approved_at = CURRENT_TIMESTAMP,
            updated_at = CURRENT_TIMESTAMP
        WHERE draft_id = ? AND user_id = ?""",
        (draft_id, user_id),
    )
    if draft["activity_type"] == "JOB" and draft["job_activity_id"]:
        conn.execute(
            "UPDATE user_job_activity SET status = 'APPROVED', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ? AND user_id = ?",
            (draft["job_activity_id"], user_id),
        )
    elif draft["activity_type"] == "LEAD" and draft["lead_activity_id"]:
        conn.execute(
            "UPDATE user_lead_activity SET status = 'APPROVED', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ? AND user_id = ?",
            (draft["lead_activity_id"], user_id),
        )
    return get_draft(conn, user_id, draft_id)


def reject_draft(conn: sqlite3.Connection, user_id: int, draft_id: int) -> dict[str, Any]:
    draft = get_draft(conn, user_id, draft_id)
    if draft["status"] == "SENT":
        raise ValueError("Cannot reject a draft that has already been sent.")
    conn.execute(
        """UPDATE email_drafts SET
            status = 'DRAFT',
            draft_stage = 'REJECTED',
            approved_at = NULL,
            updated_at = CURRENT_TIMESTAMP
        WHERE draft_id = ? AND user_id = ?""",
        (draft_id, user_id),
    )
    return get_draft(conn, user_id, draft_id)


def save_connected_gmail_account(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    email_address: str,
    credentials: dict[str, Any],
) -> dict[str, Any]:
    encrypted = encrypt_credentials(credentials)
    norm_email = email_address.strip().lower()
    conn.execute(
        """INSERT INTO user_email_accounts
        (user_id, provider, email_address, encrypted_credentials, connection_status)
        VALUES (?, 'Gmail', ?, ?, 'CONNECTED')
        ON CONFLICT(user_id, provider, email_address) DO UPDATE SET
            encrypted_credentials = excluded.encrypted_credentials,
            connection_status = 'CONNECTED',
            updated_at = CURRENT_TIMESTAMP""",
        (user_id, norm_email, encrypted),
    )
    row = conn.execute(
        """SELECT account_id, user_id, provider, email_address, connection_status, created_at, updated_at
        FROM user_email_accounts
        WHERE user_id = ? AND provider = 'Gmail' AND email_address = ?""",
        (user_id, norm_email),
    ).fetchone()
    return dict(row)


def list_user_email_accounts(conn: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT account_id, user_id, provider, email_address, connection_status, created_at, updated_at
        FROM user_email_accounts
        WHERE user_id = ?
        ORDER BY account_id DESC""",
        (user_id,),
    ).fetchall()
    accounts = [dict(r) for r in rows]
    if is_smtp_configured():
        smtp_email = get_smtp_config()[0]
        if not any((a.get("email_address") or "").strip().lower() == smtp_email.lower() and a.get("connection_status") == "CONNECTED" for a in accounts):
            accounts.insert(
                0,
                {
                    "account_id": 0,
                    "user_id": user_id,
                    "provider": "Gmail SMTP",
                    "email_address": smtp_email,
                    "connection_status": "CONNECTED",
                    "is_smtp": True,
                },
            )
    return accounts


def disconnect_email_account(conn: sqlite3.Connection, user_id: int, account_id: int) -> bool:
    cur = conn.execute(
        """UPDATE user_email_accounts
        SET connection_status = 'DISCONNECTED', encrypted_credentials = NULL, updated_at = CURRENT_TIMESTAMP
        WHERE account_id = ? AND user_id = ?""",
        (account_id, user_id),
    )
    return cur.rowcount > 0


def _refresh_account_token(conn: sqlite3.Connection, account_row: sqlite3.Row) -> str:
    creds = decrypt_credentials(account_row["encrypted_credentials"])
    refresh_token = creds.get("refresh_token")
    if not refresh_token:
        raise ValueError(
            "Gmail access token expired and no refresh token is available. Please disconnect and reconnect your Gmail account."
        )
    refreshed = refresh_access_token(str(refresh_token))
    new_access_token = refreshed.get("access_token")
    if not new_access_token:
        raise ValueError("Could not refresh Gmail access token. Please reconnect your Gmail account.")
    creds["access_token"] = new_access_token
    if refreshed.get("expires_in"):
        creds["expires_at"] = (
            datetime.now(timezone.utc) + timedelta(seconds=int(refreshed["expires_in"]) - 60)
        ).isoformat()
    conn.execute(
        "UPDATE user_email_accounts SET encrypted_credentials = ?, updated_at = CURRENT_TIMESTAMP WHERE account_id = ?",
        (encrypt_credentials(creds), account_row["account_id"]),
    )
    return str(new_access_token)


def _is_token_expired(creds: dict[str, Any]) -> bool:
    expires_at = creds.get("expires_at")
    if not expires_at:
        return False
    try:
        exp_dt = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= exp_dt
    except ValueError:
        return False


def _resolve_access_token(conn: sqlite3.Connection, account_row: sqlite3.Row) -> str:
    creds = decrypt_credentials(account_row["encrypted_credentials"])
    access_token = creds.get("access_token")
    refresh_token = creds.get("refresh_token")
    if access_token and not _is_token_expired(creds):
        return str(access_token)
    if refresh_token:
        return _refresh_account_token(conn, account_row)
    if access_token:
        return str(access_token)
    raise ValueError("Connected Gmail account has no valid OAuth token.")


def send_approved_draft(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    draft_id: int,
    account_id: int | None = None,
    idempotency_key: str | None = None,
    sender_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Send an explicitly approved draft once using idempotency, BCC, attachment, and SMTP/Gmail validation."""
    draft = get_draft(conn, user_id, draft_id)
    if draft["status"] == "SENT":
        existing = conn.execute(
            "SELECT * FROM outreach_tracking WHERE draft_id = ? AND user_id = ? ORDER BY outreach_id DESC LIMIT 1",
            (draft_id, user_id),
        ).fetchone()
        return {"already_sent": True, "outreach": dict(existing) if existing else None}

    if draft["status"] != "APPROVED":
        raise ValueError("Draft must be explicitly approved before sending.")
    if draft.get("draft_stage") == "REJECTED":
        raise ValueError("Rejected draft cannot be sent until reviewed and re-approved.")

    recipient = (draft.get("recipient_email") or "").strip()
    if not _is_valid_email(recipient):
        raise ValueError("Draft recipient_email is invalid or missing.")

    is_job_submission = draft.get("activity_type") == "JOB"
    resolved_bcc = _resolve_draft_bcc(draft)
    if is_job_submission and len(resolved_bcc) < 2:
        raise ValueError(
            "Both mandatory BCC email addresses (BCC_EMAIL_1 and BCC_EMAIL_2) must be configured before sending."
        )

    attachment_payloads = _load_draft_attachment_payloads(conn, user_id, draft_id)
    if is_job_submission and not attachment_payloads:
        raise ValueError("Candidate resume attachment is missing or not found on disk. Cannot send email.")

    # Duplicate email prevention for the same job & recruiter email
    if is_job_submission and draft.get("job_activity_id"):
        job_row = conn.execute(
            "SELECT job_id FROM user_job_activity WHERE activity_id = ? AND user_id = ?",
            (draft["job_activity_id"], user_id),
        ).fetchone()
        if job_row:
            suppressed = conn.execute(
                """SELECT 1 FROM email_suppression
                WHERE user_id = ? AND job_id = ? AND LOWER(suppressed_email) = LOWER(?)
                LIMIT 1""",
                (user_id, job_row["job_id"], recipient),
            ).fetchone()
            if suppressed:
                raise ValueError(
                    f"Duplicate submission prevented: {recipient} has already been contacted for this job."
                )

    idem_key = (idempotency_key or f"draft:{user_id}:{draft_id}").strip()
    prior_attempt = conn.execute(
        "SELECT * FROM email_send_attempts WHERE idempotency_key = ?",
        (idem_key,),
    ).fetchone()
    if prior_attempt and prior_attempt["status"] == "SENT":
        existing = conn.execute(
            "SELECT * FROM outreach_tracking WHERE draft_id = ? AND user_id = ? ORDER BY outreach_id DESC LIMIT 1",
            (draft_id, user_id),
        ).fetchone()
        return {"already_sent": True, "outreach": dict(existing) if existing else None}

    smtp_available = is_smtp_configured()
    account = None
    if account_id is not None and account_id > 0:
        account = conn.execute(
            "SELECT * FROM user_email_accounts WHERE account_id = ? AND user_id = ?",
            (account_id, user_id),
        ).fetchone()
        if not account or account["connection_status"] != "CONNECTED":
            if not smtp_available:
                raise ValueError("Selected Gmail account is not connected.")
            account = None

    use_smtp = False
    if sender_fn is None:
        if account is None:
            if not smtp_available:
                raise ValueError("No connected Gmail account or Gmail SMTP configuration found.")
            use_smtp = True
        elif smtp_available:
            smtp_email, _, _, _ = get_smtp_config()
            if smtp_email.lower() == (account["email_address"] or "").strip().lower():
                use_smtp = True

    sender_email = (
        get_smtp_config()[0]
        if use_smtp
        else (account["email_address"] if account else os.environ.get("SMTP_EMAIL", "").strip())
    )

    conn.execute(
        """INSERT OR IGNORE INTO email_send_attempts (user_id, draft_id, idempotency_key, status)
        VALUES (?, ?, ?, 'PENDING')""",
        (user_id, draft_id, idem_key),
    )

    followup_row = conn.execute(
        """SELECT f.followup_id, o.provider_thread_id
        FROM followup_tracking f
        JOIN outreach_tracking o ON o.outreach_id = f.outreach_id
        WHERE f.user_id = ? AND f.draft_id = ?
        ORDER BY f.followup_id DESC LIMIT 1""",
        (user_id, draft_id),
    ).fetchone()

    send_kwargs: dict[str, Any] = {
        "sender_email": sender_email,
        "recipient_email": recipient,
        "subject": draft["subject"] or "",
        "body": draft["body"] or "",
    }
    if resolved_bcc:
        send_kwargs["bcc_emails"] = resolved_bcc
    if attachment_payloads:
        send_kwargs["attachments"] = attachment_payloads

    try:
        if sender_fn is not None:
            if followup_row and followup_row["provider_thread_id"]:
                send_kwargs["thread_id"] = followup_row["provider_thread_id"]
            access_token = _resolve_access_token(conn, account) if account else ""
            send_result = sender_fn(access_token=access_token, **send_kwargs)
        elif use_smtp:
            send_result = send_gmail_smtp(**send_kwargs)
        else:
            if followup_row and followup_row["provider_thread_id"]:
                send_kwargs["thread_id"] = followup_row["provider_thread_id"]
            access_token = _resolve_access_token(conn, account)
            try:
                send_result = send_gmail_message(access_token=access_token, **send_kwargs)
            except httpx.HTTPStatusError as http_exc:
                if http_exc.response is not None and http_exc.response.status_code == 401:
                    refreshed_token = _refresh_account_token(conn, account)
                    send_result = send_gmail_message(access_token=refreshed_token, **send_kwargs)
                else:
                    raise
    except (GmailSendingLimitError, GmailSMTPConnectionError, GmailAuthError, Exception) as exc:
        conn.execute(
            """UPDATE email_send_attempts
            SET status = 'FAILED', error_message = ?, updated_at = CURRENT_TIMESTAMP
            WHERE idempotency_key = ?""",
            (str(exc)[:500], idem_key),
        )
        logger.error("Failed to send draft_id=%s to %s: %s", draft_id, recipient, exc)
        raise

    logger.info("Successfully sent draft_id=%s to %s (BCC count=%d)", draft_id, recipient, len(resolved_bcc))

    msg_id = send_result.get("provider_message_id")
    thread_id = send_result.get("provider_thread_id")

    conn.execute(
        """UPDATE email_send_attempts
        SET status = 'SENT', provider_message_id = ?, updated_at = CURRENT_TIMESTAMP
        WHERE idempotency_key = ?""",
        (msg_id, idem_key),
    )
    outreach_id = int(
        conn.execute(
            """INSERT INTO outreach_tracking
            (user_id, draft_id, account_id, recipient_email, bcc_emails, provider_message_id, provider_thread_id, delivery_status, reply_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'SENT', 'NONE')""",
            (
                user_id,
                draft_id,
                account["account_id"] if account else None,
                recipient,
                json.dumps(resolved_bcc) if resolved_bcc else None,
                msg_id,
                thread_id,
            ),
        ).lastrowid
    )
    conn.execute(
        """UPDATE email_drafts
        SET status = 'SENT', draft_stage = 'SENT', sent_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
        WHERE draft_id = ? AND user_id = ?""",
        (draft_id, user_id),
    )

    if draft["activity_type"] == "JOB" and draft["job_activity_id"]:
        conn.execute(
            "UPDATE user_job_activity SET status = 'SENT', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ? AND user_id = ?",
            (draft["job_activity_id"], user_id),
        )
        job_row = conn.execute(
            "SELECT job_id FROM user_job_activity WHERE activity_id = ?",
            (draft["job_activity_id"],),
        ).fetchone()
        if job_row:
            conn.execute(
                """INSERT INTO email_suppression (user_id, job_id, suppressed_email, scope, reason)
                VALUES (?, ?, ?, 'JOB', 'SENT_OUTREACH')""",
                (user_id, job_row["job_id"], recipient.lower()),
            )
    elif draft["activity_type"] == "LEAD" and draft["lead_activity_id"]:
        conn.execute(
            "UPDATE user_lead_activity SET status = 'SENT', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ? AND user_id = ?",
            (draft["lead_activity_id"], user_id),
        )
        lead_row = conn.execute(
            "SELECT business_lead_id FROM user_lead_activity WHERE activity_id = ?",
            (draft["lead_activity_id"],),
        ).fetchone()
        if lead_row:
            conn.execute(
                """INSERT INTO email_suppression (user_id, business_lead_id, suppressed_email, scope, reason)
                VALUES (?, ?, ?, 'COMPANY', 'SENT_OUTREACH')""",
                (user_id, lead_row["business_lead_id"], recipient.lower()),
            )

    if followup_row:
        conn.execute(
            """UPDATE followup_tracking
            SET status = 'SENT', sent_at = CURRENT_TIMESTAMP
            WHERE followup_id = ? AND user_id = ?""",
            (followup_row["followup_id"], user_id),
        )
    else:
        # Schedule initial Day-4 follow-up (requires user approval before sending)
        scheduled_at = (datetime.now(timezone.utc) + timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """INSERT INTO followup_tracking (user_id, outreach_id, followup_number, scheduled_at, status)
            VALUES (?, ?, 1, ?, 'PENDING')""",
            (user_id, outreach_id, scheduled_at),
        )

    outreach = conn.execute(
        "SELECT * FROM outreach_tracking WHERE outreach_id = ?",
        (outreach_id,),
    ).fetchone()
    return {"already_sent": False, "outreach": dict(outreach)}


def list_sent_outreach(conn: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT o.*, d.subject, d.recipient_name, d.email_type, d.activity_type,
                  a.email_address AS sender_email,
                  (SELECT r.reply_id FROM email_replies r
                   WHERE r.outreach_id = o.outreach_id AND r.user_id = o.user_id
                   ORDER BY r.reply_id DESC LIMIT 1) AS reply_id,
                  (SELECT r.reply_content_ref FROM email_replies r
                   WHERE r.outreach_id = o.outreach_id AND r.user_id = o.user_id
                   ORDER BY r.reply_id DESC LIMIT 1) AS latest_reply_ref,
                  (SELECT r.received_at FROM email_replies r
                   WHERE r.outreach_id = o.outreach_id AND r.user_id = o.user_id
                   ORDER BY r.reply_id DESC LIMIT 1) AS reply_received_at
        FROM outreach_tracking o
        LEFT JOIN email_drafts d ON d.draft_id = o.draft_id
        LEFT JOIN user_email_accounts a ON a.account_id = o.account_id
        WHERE o.user_id = ?
        ORDER BY o.outreach_id DESC""",
        (user_id,),
    ).fetchall()
    result: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        raw_ref = item.pop("latest_reply_ref", None)
        if raw_ref:
            try:
                parsed = json.loads(raw_ref)
                item["reply_category"] = parsed.get("category")
                item["reply_snippet"] = parsed.get("snippet")
            except (TypeError, ValueError):
                item["reply_category"] = item.get("reply_status")
                item["reply_snippet"] = str(raw_ref)
        else:
            item["reply_category"] = None
            item["reply_snippet"] = None
        result.append(item)
    return result


def get_email_notifications(conn: sqlite3.Connection, user_id: int) -> dict[str, Any]:
    """Return reply notifications if any exist, otherwise all sent recipients with 'No response'."""
    reply_rows = conn.execute(
        """SELECT r.reply_id, r.outreach_id, r.provider_message_id, r.reply_content_ref,
                  r.received_at, r.is_read,
                  o.recipient_email, o.reply_status, o.sent_at,
                  d.recipient_name, d.subject
        FROM email_replies r
        JOIN outreach_tracking o ON o.outreach_id = r.outreach_id
        LEFT JOIN email_drafts d ON d.draft_id = o.draft_id
        WHERE r.user_id = ?
        ORDER BY r.reply_id DESC""",
        (user_id,),
    ).fetchall()

    replied: list[dict[str, Any]] = []
    replied_outreach_ids: set[int] = set()
    unread_count = 0
    for r in reply_rows:
        item = dict(r)
        replied_outreach_ids.add(int(item["outreach_id"]))
        if not item.get("is_read"):
            unread_count += 1
        snippet = ""
        category = item.get("reply_status") or "REPLIED"
        raw_ref = item.pop("reply_content_ref", None)
        if raw_ref:
            try:
                parsed = json.loads(raw_ref)
                snippet = str(parsed.get("snippet") or "")
                category = str(parsed.get("category") or category)
            except (TypeError, ValueError):
                snippet = str(raw_ref)
        display_name = (item.get("recipient_name") or "").strip() or item.get("recipient_email") or "Unknown"
        replied.append(
            {
                "reply_id": item["reply_id"],
                "outreach_id": item["outreach_id"],
                "recipient_name": display_name,
                "recipient_email": item["recipient_email"],
                "subject": item.get("subject") or "(No subject)",
                "reply_snippet": snippet,
                "reply_category": category,
                "received_at": item["received_at"],
                "is_read": bool(item.get("is_read")),
            }
        )

    sent_rows = conn.execute(
        """SELECT o.outreach_id, o.recipient_email, o.sent_at, o.reply_status,
                  d.recipient_name, d.subject
        FROM outreach_tracking o
        LEFT JOIN email_drafts d ON d.draft_id = o.draft_id
        WHERE o.user_id = ?
        ORDER BY o.outreach_id DESC""",
        (user_id,),
    ).fetchall()

    no_response: list[dict[str, Any]] = []
    for s in sent_rows:
        if int(s["outreach_id"]) in replied_outreach_ids:
            continue
        display_name = (s["recipient_name"] or "").strip() or s["recipient_email"] or "Unknown"
        no_response.append(
            {
                "outreach_id": s["outreach_id"],
                "recipient_name": display_name,
                "recipient_email": s["recipient_email"],
                "subject": s["subject"] or "(No subject)",
                "sent_at": s["sent_at"],
                "caption": "No response",
            }
        )

    return {
        "mode": "REPLIES" if replied else "NO_RESPONSE",
        "replied": replied,
        "no_response": no_response,
        "replied_count": len(replied),
        "no_response_count": len(no_response),
        "all_sent_count": len(sent_rows),
        "unread_count": unread_count,
    }


def mark_reply_read(conn: sqlite3.Connection, user_id: int, reply_id: int) -> bool:
    cur = conn.execute(
        "UPDATE email_replies SET is_read = 1 WHERE reply_id = ? AND user_id = ?",
        (reply_id, user_id),
    )
    return cur.rowcount > 0


def mark_all_replies_read(conn: sqlite3.Connection, user_id: int) -> int:
    cur = conn.execute(
        "UPDATE email_replies SET is_read = 1 WHERE user_id = ? AND is_read = 0",
        (user_id,),
    )
    return int(cur.rowcount)


def sync_gmail_replies(
    conn: sqlite3.Connection,
    user_id: int,
    *,
    fetch_thread_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Check connected Gmail threads for any new replies to sent outreach emails."""
    rows = conn.execute(
        """SELECT o.outreach_id, o.provider_message_id, o.provider_thread_id,
                  o.account_id, o.recipient_email,
                  a.email_address AS sender_email, a.encrypted_credentials, a.connection_status
        FROM outreach_tracking o
        JOIN user_email_accounts a ON a.account_id = o.account_id
        WHERE o.user_id = ?
          AND o.provider_thread_id IS NOT NULL
          AND o.provider_thread_id != ''
          AND a.connection_status = 'CONNECTED'
        ORDER BY o.outreach_id DESC""",
        (user_id,),
    ).fetchall()

    fetcher = fetch_thread_fn or fetch_thread_messages
    checked = 0
    new_replies = 0
    errors: list[str] = []

    existing_msg_ids = {
        str(r["provider_message_id"])
        for r in conn.execute(
            "SELECT provider_message_id FROM email_replies WHERE user_id = ? AND provider_message_id IS NOT NULL",
            (user_id,),
        ).fetchall()
    }

    for row in rows:
        checked += 1
        sender_email = (row["sender_email"] or "").strip().lower()
        sent_msg_id = (row["provider_message_id"] or "").strip()
        thread_id = (row["provider_thread_id"] or "").strip()
        try:
            access_token = _resolve_access_token(conn, row)
            try:
                messages = fetcher(access_token=access_token, thread_id=thread_id)
            except httpx.HTTPStatusError as http_exc:
                if http_exc.response is not None and http_exc.response.status_code == 401:
                    refreshed_token = _refresh_account_token(conn, row)
                    messages = fetcher(access_token=refreshed_token, thread_id=thread_id)
                else:
                    raise
        except Exception as exc:
            errors.append(f"Thread {thread_id}: {exc}")
            continue

        for raw_msg in messages or []:
            parsed = parse_gmail_message(raw_msg)
            msg_id = parsed["provider_message_id"]
            if not msg_id or msg_id == sent_msg_id or msg_id in existing_msg_ids:
                continue
            if sender_email and parsed["from_email"] == sender_email:
                continue
            process_incoming_reply(
                conn,
                user_id=user_id,
                outreach_id=int(row["outreach_id"]),
                provider_message_id=msg_id,
                subject=parsed["subject"],
                reply_text=parsed["body_text"] or parsed["snippet"],
            )
            existing_msg_ids.add(msg_id)
            new_replies += 1

    return {
        "checked_threads": checked,
        "new_replies": new_replies,
        "errors": errors,
        "notifications": get_email_notifications(conn, user_id),
    }


def process_incoming_reply(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    outreach_id: int,
    provider_message_id: str,
    subject: str,
    reply_text: str,
) -> dict[str, Any]:
    """Record a matched reply, classify it, and cancel follow-ups for genuine replies."""
    outreach = conn.execute(
        "SELECT * FROM outreach_tracking WHERE outreach_id = ? AND user_id = ?",
        (outreach_id, user_id),
    ).fetchone()
    if not outreach:
        raise LookupError("Outreach record not found")

    if provider_message_id:
        existing_reply = conn.execute(
            """SELECT * FROM email_replies
            WHERE user_id = ? AND outreach_id = ? AND provider_message_id = ?
            ORDER BY reply_id DESC LIMIT 1""",
            (user_id, outreach_id, provider_message_id),
        ).fetchone()
        if existing_reply:
            return {
                "reply": dict(existing_reply),
                "classification": {"category": outreach["reply_status"], "duplicate": True},
                "duplicate": True,
            }

    classification = classify_reply(subject=subject, reply_text=reply_text)
    category = str(classification["category"])

    reply_id = int(
        conn.execute(
            """INSERT INTO email_replies
            (user_id, outreach_id, provider_message_id, reply_content_ref, is_read)
            VALUES (?, ?, ?, ?, 0)""",
            (
                user_id,
                outreach_id,
                provider_message_id,
                json.dumps({"category": category, "snippet": reply_text[:500]}, ensure_ascii=False),
            ),
        ).lastrowid
    )

    is_ooo = category == "OUT_OF_OFFICE"
    conn.execute(
        "UPDATE outreach_tracking SET reply_status = ? WHERE outreach_id = ?",
        (category, outreach_id),
    )

    if not is_ooo:
        # Genuine reply: mark activity REPLIED and cancel pending follow-ups
        conn.execute(
            """UPDATE followup_tracking
            SET status = 'CANCELLED'
            WHERE outreach_id = ? AND user_id = ? AND status IN ('PENDING', 'DRAFTED', 'APPROVED')""",
            (outreach_id, user_id),
        )
        if outreach["draft_id"]:
            draft = conn.execute(
                "SELECT activity_type, job_activity_id, lead_activity_id FROM email_drafts WHERE draft_id = ?",
                (outreach["draft_id"],),
            ).fetchone()
            if draft:
                if draft["activity_type"] == "JOB" and draft["job_activity_id"]:
                    conn.execute(
                        "UPDATE user_job_activity SET status = 'REPLIED', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ?",
                        (draft["job_activity_id"],),
                    )
                elif draft["activity_type"] == "LEAD" and draft["lead_activity_id"]:
                    conn.execute(
                        "UPDATE user_lead_activity SET status = 'REPLIED', updated_at = CURRENT_TIMESTAMP WHERE activity_id = ?",
                        (draft["lead_activity_id"],),
                    )

    reply_row = conn.execute("SELECT * FROM email_replies WHERE reply_id = ?", (reply_id,)).fetchone()
    return {"reply": dict(reply_row), "classification": classification}


def list_user_replies(conn: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT r.*, o.recipient_email, o.reply_status, d.subject
        FROM email_replies r
        JOIN outreach_tracking o ON o.outreach_id = r.outreach_id
        LEFT JOIN email_drafts d ON d.draft_id = o.draft_id
        WHERE r.user_id = ?
        ORDER BY r.reply_id DESC""",
        (user_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def list_user_followups(conn: sqlite3.Connection, user_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT f.*, o.recipient_email, o.reply_status, d.subject AS original_subject
        FROM followup_tracking f
        JOIN outreach_tracking o ON o.outreach_id = f.outreach_id
        LEFT JOIN email_drafts d ON d.draft_id = o.draft_id
        WHERE f.user_id = ?
        ORDER BY f.followup_id DESC""",
        (user_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def approve_followup(conn: sqlite3.Connection, user_id: int, followup_id: int) -> dict[str, Any]:
    row = conn.execute(
        """SELECT f.*, o.recipient_email, o.reply_status, o.draft_id AS orig_draft_id
        FROM followup_tracking f
        JOIN outreach_tracking o ON o.outreach_id = f.outreach_id
        WHERE f.followup_id = ? AND f.user_id = ?""",
        (followup_id, user_id),
    ).fetchone()
    if not row:
        raise LookupError("Follow-up not found")
    if row["status"] == "CANCELLED":
        raise ValueError("Cannot approve a cancelled follow-up.")
    if row["status"] == "SENT":
        raise ValueError("This follow-up has already been sent.")
    if row["status"] == "APPROVED":
        return dict(row)

    # Generate follow-up draft if not yet created
    draft_id = row["draft_id"]
    if not draft_id and row["orig_draft_id"]:
        orig = conn.execute(
            "SELECT * FROM email_drafts WHERE draft_id = ?",
            (row["orig_draft_id"],),
        ).fetchone()
        if orig:
            profile = get_user_with_profile(conn, user_id) or {}
            gen = generate_followup_draft(
                followup_number=row["followup_number"],
                original_subject=orig["subject"] or "",
                original_body=orig["body"] or "",
                recipient_name=orig["recipient_name"],
                user_profile=profile,
            )
            draft_id = int(
                conn.execute(
                    """INSERT INTO email_drafts
                    (user_id, activity_type, job_activity_id, lead_activity_id,
                     recipient_email, recipient_name, email_type, subject, body, status, draft_stage, approved_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'FOLLOWUP_EMAIL', ?, ?, 'APPROVED', 'APPROVED', CURRENT_TIMESTAMP)""",
                    (
                        user_id,
                        orig["activity_type"],
                        orig["job_activity_id"],
                        orig["lead_activity_id"],
                        orig["recipient_email"],
                        orig["recipient_name"],
                        gen["subject"],
                        gen["body"],
                    ),
                ).lastrowid
            )

    conn.execute(
        """UPDATE followup_tracking
        SET status = 'APPROVED', draft_id = COALESCE(?, draft_id)
        WHERE followup_id = ? AND user_id = ?""",
        (draft_id, followup_id, user_id),
    )
    updated = conn.execute("SELECT * FROM followup_tracking WHERE followup_id = ?", (followup_id,)).fetchone()
    return dict(updated)


def cancel_followup(conn: sqlite3.Connection, user_id: int, followup_id: int) -> dict[str, Any]:
    cur = conn.execute(
        "UPDATE followup_tracking SET status = 'CANCELLED' WHERE followup_id = ? AND user_id = ?",
        (followup_id, user_id),
    )
    if cur.rowcount == 0:
        raise LookupError("Follow-up not found")
    row = conn.execute("SELECT * FROM followup_tracking WHERE followup_id = ?", (followup_id,)).fetchone()
    return dict(row)
