"""User-specific search history, activity tracking, and personalized filtering."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from modules.database_manager import (
    normalize_url,
    upsert_user_job_activity,
    upsert_user_lead_activity,
)
from modules.database_migrations import ACTIVITY_STATUSES

DEFAULT_HIDDEN_STATUSES = frozenset(
    {"SENT", "REPLIED", "FOLLOWUP", "DISMISSED"}
)
VISIBLE_BY_DEFAULT_STATUSES = frozenset({"VIEWED", "SAVED", "SELECTED", "DRAFTED", "APPROVED"})


def get_user_job_status_map(conn: sqlite3.Connection, user_id: int) -> dict[int, str]:
    rows = conn.execute(
        "SELECT job_id, status FROM user_job_activity WHERE user_id = ?",
        (user_id,),
    ).fetchall()
    return {int(r["job_id"]): str(r["status"]).upper() for r in rows}


def get_user_lead_status_map(conn: sqlite3.Connection, user_id: int) -> dict[int, str]:
    rows = conn.execute(
        "SELECT business_lead_id, status FROM user_lead_activity WHERE user_id = ?",
        (user_id,),
    ).fetchall()
    return {int(r["business_lead_id"]): str(r["status"]).upper() for r in rows}


def _get_user_suppressed_emails(conn: sqlite3.Connection, user_id: int) -> set[str]:
    rows = conn.execute(
        """SELECT suppressed_email FROM email_suppression
        WHERE user_id = ? AND suppressed_email IS NOT NULL""",
        (user_id,),
    ).fetchall()
    emails = {str(r["suppressed_email"]).strip().lower() for r in rows if str(r["suppressed_email"]).strip()}

    sent_outreach_rows = conn.execute(
        """SELECT o.recipient_email
        FROM outreach_tracking o
        WHERE o.user_id = ? AND o.delivery_status = 'SENT' AND o.recipient_email IS NOT NULL""",
        (user_id,),
    ).fetchall()
    emails.update(
        str(r["recipient_email"]).strip().lower()
        for r in sent_outreach_rows
        if str(r["recipient_email"]).strip()
    )
    return emails


def _parse_email_field(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip().lower() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip().lower() for x in parsed if str(x).strip()]
            except Exception:
                pass
        return [s.lower()] if "@" in s else []
    return []


def get_user_suppressed_job_ids(conn: sqlite3.Connection, user_id: int) -> set[int]:
    rows = conn.execute(
        """SELECT job_id FROM email_suppression
        WHERE user_id = ? AND job_id IS NOT NULL AND scope = 'JOB'""",
        (user_id,),
    ).fetchall()
    suppressed = {int(r["job_id"]) for r in rows}

    # Also suppress any job_id whose status is SENT/REPLIED/FOLLOWUP/DISMISSED
    sent_rows = conn.execute(
        """SELECT job_id FROM user_job_activity
        WHERE user_id = ? AND status IN ('SENT', 'REPLIED', 'FOLLOWUP', 'DISMISSED')""",
        (user_id,),
    ).fetchall()
    suppressed.update(int(r["job_id"]) for r in sent_rows)

    # Suppress all jobs belonging to recruiters/persons to whom the user has already SENT an email
    # (never triggered by DRAFTED/SELECTED/APPROVED—only SENT/REPLIED/FOLLOWUP/DISMISSED or email_suppression).
    sent_only_job_ids = {int(r["job_id"]) for r in sent_rows} | {int(r["job_id"]) for r in rows}
    if sent_only_job_ids:
        placeholders = ",".join("?" for _ in sent_only_job_ids)
        sent_rec_rows = conn.execute(
            f"SELECT DISTINCT recruiter_id FROM job_recruiter_contacts WHERE job_id IN ({placeholders})",
            tuple(sent_only_job_ids),
        ).fetchall()
        sent_rec_ids = [int(r["recruiter_id"]) for r in sent_rec_rows if r["recruiter_id"] is not None]
        if sent_rec_ids:
            r_ph = ",".join("?" for _ in sent_rec_ids)
            other_jobs = conn.execute(
                f"SELECT job_id FROM job_recruiter_contacts WHERE recruiter_id IN ({r_ph})",
                tuple(sent_rec_ids),
            ).fetchall()
            suppressed.update(int(r["job_id"]) for r in other_jobs)

    suppressed_emails = _get_user_suppressed_emails(conn, user_id)
    if suppressed_emails:
        rec_rows = conn.execute(
            """SELECT jrc.job_id, r.recruiter_email
            FROM job_recruiter_contacts jrc
            JOIN recruiters r ON r.id = jrc.recruiter_id"""
        ).fetchall()
        for rr in rec_rows:
            if any(em in suppressed_emails for em in _parse_email_field(rr["recruiter_email"])):
                suppressed.add(int(rr["job_id"]))

        ps_email_rows = conn.execute(
            """SELECT job_id, source_email_addresses
            FROM post_sources
            WHERE job_id IS NOT NULL AND source_email_addresses IS NOT NULL"""
        ).fetchall()
        for pr in ps_email_rows:
            if any(em in suppressed_emails for em in _parse_email_field(pr["source_email_addresses"])):
                suppressed.add(int(pr["job_id"]))

    if suppressed:
        placeholders = ",".join("?" for _ in suppressed)
        url_rows = conn.execute(
            f"SELECT post_url FROM post_sources WHERE job_id IN ({placeholders}) AND post_url IS NOT NULL",
            tuple(suppressed),
        ).fetchall()
        sent_urls = {normalize_url(r["post_url"]) for r in url_rows if normalize_url(r["post_url"])}
        if sent_urls:
            all_job_urls = conn.execute(
                "SELECT job_id, post_url FROM post_sources WHERE job_id IS NOT NULL AND post_url IS NOT NULL"
            ).fetchall()
            for r in all_job_urls:
                if normalize_url(r["post_url"]) in sent_urls:
                    suppressed.add(int(r["job_id"]))

    return suppressed


def get_user_suppressed_lead_ids(conn: sqlite3.Connection, user_id: int) -> set[int]:
    rows = conn.execute(
        """SELECT business_lead_id FROM email_suppression
        WHERE user_id = ? AND business_lead_id IS NOT NULL AND scope = 'COMPANY'""",
        (user_id,),
    ).fetchall()
    suppressed = {int(r["business_lead_id"]) for r in rows}

    sent_rows = conn.execute(
        """SELECT business_lead_id FROM user_lead_activity
        WHERE user_id = ? AND status IN ('SENT', 'REPLIED', 'FOLLOWUP', 'DISMISSED')""",
        (user_id,),
    ).fetchall()
    suppressed.update(int(r["business_lead_id"]) for r in sent_rows)

    suppressed_emails = _get_user_suppressed_emails(conn, user_id)
    if suppressed_emails:
        contact_rows = conn.execute(
            """SELECT blc.business_lead_id, c.contact_email
            FROM business_lead_contacts blc
            JOIN business_contacts c ON c.id = blc.contact_id"""
        ).fetchall()
        for cr in contact_rows:
            if any(em in suppressed_emails for em in _parse_email_field(cr["contact_email"])):
                suppressed.add(int(cr["business_lead_id"]))

    if suppressed:
        placeholders = ",".join("?" for _ in suppressed)
        url_rows = conn.execute(
            f"SELECT post_url FROM post_sources WHERE business_lead_id IN ({placeholders}) AND post_url IS NOT NULL",
            tuple(suppressed),
        ).fetchall()
        sent_urls = {normalize_url(r["post_url"]) for r in url_rows if normalize_url(r["post_url"])}
        if sent_urls:
            all_lead_urls = conn.execute(
                "SELECT business_lead_id, post_url FROM post_sources WHERE business_lead_id IS NOT NULL AND post_url IS NOT NULL"
            ).fetchall()
            for r in all_lead_urls:
                if normalize_url(r["post_url"]) in sent_urls:
                    suppressed.add(int(r["business_lead_id"]))

    return suppressed


def filter_posts_for_user(
    conn: sqlite3.Connection,
    user_id: int,
    posts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Exclude posts whose linked job, lead, or email has already been sent/suppressed for this user."""
    suppressed_jobs = get_user_suppressed_job_ids(conn, user_id)
    suppressed_leads = get_user_suppressed_lead_ids(conn, user_id)
    suppressed_emails = _get_user_suppressed_emails(conn, user_id)
    filtered: list[dict[str, Any]] = []
    for p in posts:
        jid = p.get("job_id")
        lid = p.get("business_lead_id")
        if jid is not None and int(jid) in suppressed_jobs:
            continue
        if lid is not None and int(lid) in suppressed_leads:
            continue
        post_emails = _parse_email_field(p.get("source_email_addresses"))
        if suppressed_emails and any(em in suppressed_emails for em in post_emails):
            continue
        filtered.append(p)
    return filtered


def filter_jobs_for_user(
    conn: sqlite3.Connection,
    user_id: int,
    jobs: list[dict[str, Any]],
    *,
    include_processed: bool = False,
) -> list[dict[str, Any]]:
    """Annotate jobs with user_status and optionally hide processed/suppressed opportunities."""
    status_map = get_user_job_status_map(conn, user_id)
    suppressed_ids = get_user_suppressed_job_ids(conn, user_id)
    filtered: list[dict[str, Any]] = []
    for job in jobs:
        jid = int(job["id"])
        user_status = status_map.get(jid)
        job["user_status"] = user_status
        job["is_suppressed"] = jid in suppressed_ids
        if not include_processed and (
            user_status in DEFAULT_HIDDEN_STATUSES or jid in suppressed_ids
        ):
            continue
        filtered.append(job)
    return filtered


def filter_leads_for_user(
    conn: sqlite3.Connection,
    user_id: int,
    leads: list[dict[str, Any]],
    *,
    include_processed: bool = False,
) -> list[dict[str, Any]]:
    """Annotate leads with user_status and optionally hide processed/suppressed companies."""
    status_map = get_user_lead_status_map(conn, user_id)
    suppressed_ids = get_user_suppressed_lead_ids(conn, user_id)
    filtered: list[dict[str, Any]] = []
    for lead in leads:
        lid = int(lead["id"])
        user_status = status_map.get(lid)
        lead["user_status"] = user_status
        lead["is_suppressed"] = lid in suppressed_ids
        if not include_processed and (
            user_status in DEFAULT_HIDDEN_STATUSES or lid in suppressed_ids
        ):
            continue
        filtered.append(lead)
    return filtered


def set_job_activity(
    conn: sqlite3.Connection,
    user_id: int,
    job_id: int,
    status: str,
    search_id: int | None = None,
) -> dict[str, Any]:
    exists = conn.execute("SELECT id FROM job_requirements WHERE id = ?", (job_id,)).fetchone()
    if not exists:
        raise LookupError("Job requirement not found")
    act_id = upsert_user_job_activity(conn, user_id, job_id, status=status, search_id=search_id)
    row = conn.execute("SELECT * FROM user_job_activity WHERE activity_id = ?", (act_id,)).fetchone()
    return dict(row)


def set_lead_activity(
    conn: sqlite3.Connection,
    user_id: int,
    lead_id: int,
    status: str,
    search_id: int | None = None,
) -> dict[str, Any]:
    exists = conn.execute("SELECT id FROM business_leads WHERE id = ?", (lead_id,)).fetchone()
    if not exists:
        raise LookupError("Business lead not found")
    act_id = upsert_user_lead_activity(conn, user_id, lead_id, status=status, search_id=search_id)
    row = conn.execute("SELECT * FROM user_lead_activity WHERE activity_id = ?", (act_id,)).fetchone()
    return dict(row)


def get_user_search_history(
    conn: sqlite3.Connection,
    user_id: int,
    limit: int = 50,
    include_drafted: bool = False,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT search_id, search_query, search_mode, search_filters, result_count, created_at
        FROM user_searches
        WHERE user_id = ?
        ORDER BY search_id DESC
        LIMIT ?""",
        (user_id, max(1, min(limit, 200))),
    ).fetchall()
    searches = [dict(r) for r in rows]
    if not searches:
        return searches

    has_shp = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='search_history_posts'"
    ).fetchone()
    if not has_shp:
        return searches

    search_ids = [int(s["search_id"]) for s in searches]
    placeholders = ",".join("?" for _ in search_ids)
    post_rows = conn.execute(
        f"""SELECT
                shp.history_post_id,
                shp.search_id,
                shp.user_id,
                shp.source_key,
                shp.search_mode,
                shp.job_id,
                shp.business_lead_id,
                shp.post_url,
                COALESCE(
                    (SELECT ps.linkedin_profile_url FROM post_sources ps
                     WHERE ps.job_id = shp.job_id AND ps.linkedin_profile_url IS NOT NULL AND TRIM(ps.linkedin_profile_url) != ''
                     ORDER BY ps.id DESC LIMIT 1),
                    (SELECT ps2.linkedin_profile_url FROM post_sources ps2
                     WHERE ps2.source_key = shp.source_key AND ps2.linkedin_profile_url IS NOT NULL AND TRIM(ps2.linkedin_profile_url) != ''
                     ORDER BY ps2.id DESC LIMIT 1)
                ) AS linkedin_profile_url,
                shp.activity_urn,
                shp.linkedin_author,
                COALESCE(j.job_title, shp.job_title) AS job_title,
                COALESCE(j.company_name, shp.company_name) AS company_name,
                COALESCE(j.location, shp.location) AS location,
                shp.date_text,
                shp.original_content,
                shp.extraction_status,
                shp.error_message,
                shp.draft_status,
                shp.draft_id,
                shp.removed_from_history,
                shp.drafted_at,
                shp.created_at,
                shp.updated_at,
                uja.status AS activity_status,
                uja.activity_id AS activity_id,
                (SELECT ed.draft_id
                 FROM email_drafts ed
                 JOIN user_job_activity uja2 ON uja2.activity_id = ed.job_activity_id
                 WHERE ed.user_id = shp.user_id AND uja2.job_id = shp.job_id
                 ORDER BY ed.draft_id DESC LIMIT 1) AS active_job_draft_id
            FROM search_history_posts shp
            LEFT JOIN job_requirements j ON j.id = shp.job_id
            LEFT JOIN user_job_activity uja ON uja.user_id = shp.user_id AND uja.job_id = shp.job_id
            WHERE shp.user_id = ?
              AND shp.search_id IN ({placeholders})
            ORDER BY shp.history_post_id DESC""",
        [user_id, *search_ids],
    ).fetchall()

    grouped: dict[int, list[dict[str, Any]]] = {sid: [] for sid in search_ids}
    failed_grouped: dict[int, list[dict[str, Any]]] = {sid: [] for sid in search_ids}
    drafted_counts: dict[int, int] = {sid: 0 for sid in search_ids}

    for prow in post_rows:
        item = dict(prow)
        sid = int(item["search_id"])
        ext_status = (item.get("extraction_status") or "").upper()
        has_draft = bool(
            item.get("removed_from_history") == 1
            or (item.get("draft_status") or "").upper() == "DRAFTED"
            or item.get("active_job_draft_id") is not None
        )
        if ext_status == "FAILED":
            failed_grouped[sid].append(item)
            continue
        if ext_status == "REJECTED":
            continue
        if has_draft:
            drafted_counts[sid] += 1
            if not include_drafted:
                continue
        grouped[sid].append(item)

    for s in searches:
        sid = int(s["search_id"])
        s["posts"] = grouped[sid]
        s["failed_posts"] = failed_grouped[sid]
        s["retained_count"] = max(0, len(grouped[sid]) - (drafted_counts[sid] if include_drafted else 0))
        s["drafted_count"] = drafted_counts[sid]
        s["failed_count"] = len(failed_grouped[sid])

    return searches


def get_user_activity_feed(
    conn: sqlite3.Connection,
    user_id: int,
    *,
    kind: str = "ALL",
    status: str = "ALL",
) -> dict[str, Any]:
    norm_kind = (kind or "ALL").strip().upper()
    norm_status = (status or "ALL").strip().upper()
    if norm_status != "ALL" and norm_status not in ACTIVITY_STATUSES:
        raise ValueError(f"Unsupported activity status: {status}")

    jobs: list[dict[str, Any]] = []
    leads: list[dict[str, Any]] = []

    if norm_kind in {"ALL", "JOB"}:
        sql = """
            SELECT a.activity_id, a.job_id, a.search_id, a.status, a.created_at, a.updated_at,
                   j.job_title, j.company_name, j.location, j.country, j.work_mode, j.confidence
            FROM user_job_activity a
            JOIN job_requirements j ON j.id = a.job_id
            WHERE a.user_id = ?
        """
        params: list[Any] = [user_id]
        if norm_status != "ALL":
            sql += " AND a.status = ?"
            params.append(norm_status)
        sql += " ORDER BY a.updated_at DESC, a.activity_id DESC"
        jobs = [dict(r) for r in conn.execute(sql, params).fetchall()]

    if norm_kind in {"ALL", "LEAD"}:
        sql = """
            SELECT a.activity_id, a.business_lead_id, a.search_id, a.status, a.created_at, a.updated_at,
                   b.business_name, b.business_category, b.business_role, b.lead_classification,
                   b.location, b.country, b.confidence
            FROM user_lead_activity a
            JOIN business_leads b ON b.id = a.business_lead_id
            WHERE a.user_id = ?
        """
        params = [user_id]
        if norm_status != "ALL":
            sql += " AND a.status = ?"
            params.append(norm_status)
        sql += " ORDER BY a.updated_at DESC, a.activity_id DESC"
        leads = [dict(r) for r in conn.execute(sql, params).fetchall()]

    summary = {
        "total": len(jobs) + len(leads),
        "selected": sum(1 for x in jobs + leads if x.get("status") == "SELECTED"),
        "drafted": sum(1 for x in jobs + leads if x.get("status") == "DRAFTED"),
        "approved": sum(1 for x in jobs + leads if x.get("status") == "APPROVED"),
        "sent": sum(1 for x in jobs + leads if x.get("status") == "SENT"),
        "replied": sum(1 for x in jobs + leads if x.get("status") == "REPLIED"),
        "completed": sum(1 for x in jobs + leads if x.get("status") in {"SENT", "REPLIED"}),
    }
    return {"jobs": jobs, "leads": leads, "summary": summary}


def get_user_dashboard_metrics(conn: sqlite3.Connection, user_id: int) -> dict[str, int]:
    total_searches = int(
        conn.execute("SELECT COUNT(*) FROM user_searches WHERE user_id = ?", (user_id,)).fetchone()[0]
    )
    selected_jobs = int(
        conn.execute(
            "SELECT COUNT(*) FROM user_job_activity WHERE user_id = ? AND status = 'SELECTED'",
            (user_id,),
        ).fetchone()[0]
    )
    selected_leads = int(
        conn.execute(
            "SELECT COUNT(*) FROM user_lead_activity WHERE user_id = ? AND status = 'SELECTED'",
            (user_id,),
        ).fetchone()[0]
    )
    drafts_pending = int(
        conn.execute(
            "SELECT COUNT(*) FROM email_drafts WHERE user_id = ? AND status = 'DRAFT'",
            (user_id,),
        ).fetchone()[0]
    )
    emails_sent = int(
        conn.execute("SELECT COUNT(*) FROM outreach_tracking WHERE user_id = ?", (user_id,)).fetchone()[0]
    )
    replies_received = int(
        conn.execute("SELECT COUNT(*) FROM email_replies WHERE user_id = ?", (user_id,)).fetchone()[0]
    )
    followups_pending = int(
        conn.execute(
            "SELECT COUNT(*) FROM followup_tracking WHERE user_id = ? AND status IN ('PENDING', 'DRAFTED')",
            (user_id,),
        ).fetchone()[0]
    )
    return {
        "total_searches": total_searches,
        "selected_opportunities": selected_jobs + selected_leads,
        "selected_jobs": selected_jobs,
        "selected_leads": selected_leads,
        "drafts_pending": drafts_pending,
        "emails_sent": emails_sent,
        "replies_received": replies_received,
        "followups_pending": followups_pending,
    }
