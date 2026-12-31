"""Tests for personalized email quality, search history persistence, and draft-only removal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as recruitiq_app
from modules import database_manager
from modules.ai.email_generator import generate_personalized_email
from modules.email.gmail_service import build_submission_email_message, render_email_html
from modules.services.activity_service import get_user_search_history


def _setup_temp_app(monkeypatch, tmp_path):
    db_path = tmp_path / "test_recruitiq.db"
    monkeypatch.setattr(recruitiq_app, "DB", db_path)
    monkeypatch.setattr(database_manager, "DEFAULT_DB", db_path)
    conn = database_manager.connect_database(db_path)
    conn.close()
    return db_path


def _register_and_login(client: TestClient, full_name: str, email: str, password: str = "StrongPass2026!"):
    r = client.post("/api/auth/register", json={
        "full_name": full_name,
        "email": email,
        "password": password,
        "confirm_password": password,
        "accepted_terms": True,
        "company_name": "JP IT Staffing",
    })
    assert r.status_code in (200, 201), r.text
    login = client.post("/api/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    return client.cookies.get("recruitiq_csrf")


def test_personalized_email_filters_to_relevant_skills_projects_and_renders_html():
    candidate_json = {
        "candidate": {
            "full_name": "Aarav Mehta",
            "email": "aarav@example.com",
            "phone": "+1-512-555-0111",
            "linkedin_url": "https://linkedin.com/in/aarav",
            "current_location": "Austin, TX",
            "relocation_preference": "Yes",
            "work_authorization": "H1B",
            "availability": "Immediate",
            "total_experience": 7,
        },
        "professional_profile": {
            "primary_domain": "Backend Cloud Engineering",
            "current_job_title": "Senior Python Developer",
            "programming_languages": ["Python", "Ruby", "COBOL"],
            "frameworks": ["FastAPI", "Rails"],
            "cloud_platforms": ["AWS", "Heroku"],
            "databases": ["PostgreSQL", "Oracle"],
            "tools": ["Docker", "Photoshop"],
            "key_achievements": [
                "Reduced FastAPI microservice p99 latency by 45% on AWS.",
                "Designed marketing brochures in Photoshop for internal events.",
            ],
        },
        "employment_history": [
            {
                "job_title": "Senior Python Backend Engineer",
                "company": "CloudScale Inc",
                "duration": "2022–Present",
                "responsibilities": [
                    "Built FastAPI REST APIs backed by PostgreSQL and deployed on AWS with Docker.",
                ],
                "technologies_used": ["Python", "FastAPI", "PostgreSQL", "AWS", "Docker"],
            },
            {
                "job_title": "Legacy Print Designer",
                "company": "PrintCo",
                "duration": "2018–2019",
                "responsibilities": [
                    "Created print layouts and flyers using Photoshop.",
                ],
                "technologies_used": ["Photoshop"],
            },
        ],
        "projects": [
            {
                "project_name": "Async Billing API",
                "description": "High-throughput FastAPI billing service on AWS with PostgreSQL.",
                "technologies": ["Python", "FastAPI", "AWS", "PostgreSQL"],
            },
            {
                "project_name": "Photo Collage App",
                "description": "Desktop collage editor built with Photoshop templates.",
                "technologies": ["Photoshop"],
            },
        ],
        "certifications": ["AWS Certified Solutions Architect", "Adobe Photoshop Associate"],
    }

    jd = (
        "Hiring Senior Python FastAPI Developer in Austin, TX (Remote). "
        "Must have hands-on Python, FastAPI, PostgreSQL, AWS, and Docker experience "
        "building scalable backend microservices."
    )
    ctx = {
        "job_title": "Senior Python FastAPI Developer",
        "company_name": "LoneStar Tech",
        "location": "Austin, TX",
        "work_mode": "Remote",
        "recruiter_name": "Sarah Jenkins",
        "recruiter_email": "sarah@lonestar.example.com",
        "recruiter_phone": "+1-512-555-0199",
        "required_skills": "Python, FastAPI, PostgreSQL, AWS, Docker",
        "original_content": jd,
        "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:777",
    }

    result = generate_personalized_email(
        email_type="RECRUITER_SUBMISSION",
        tone="professional",
        opportunity_context=ctx,
        user_profile={"full_name": "Recruiter One", "company_name": "JP IT Staffing", "email": "rec@jpitstaffing.com"},
        candidate_json=candidate_json,
        match_result={"matching_skills": ["Python", "FastAPI", "PostgreSQL", "AWS", "Docker"], "overall_score": 92},
        sender_work_email="rec@jpitstaffing.com",
    )

    body = result["body"]
    assert result["subject"] == "Candidate Submission – Senior Python FastAPI Developer – Aarav Mehta"
    assert "Dear Sarah Jenkins," in body
    assert "ROLE-ALIGNED TECHNICAL SUMMARY:" in body
    assert "KEY MATCHING EXPERIENCE & PROJECT HIGHLIGHTS:" in body
    assert "Core Languages & Frameworks: Python, FastAPI, Ruby, COBOL" in body
    assert "Cloud, Databases & Tools: PostgreSQL, AWS, Docker, Photoshop" in body
    assert "whose background in Python, FastAPI, PostgreSQL, AWS directly aligns" in body
    # Unrelated legacy projects/certs must NOT be highlighted
    assert "PrintCo" not in body
    assert "Photo Collage App" not in body
    assert "Async Billing API" in body
    assert "AWS Certified Solutions Architect" in body

    html_out = render_email_html(body)
    assert "<strong>Core Languages &amp; Frameworks:</strong>" in html_out
    assert "<ul " in html_out and "<li " in html_out
    assert "https://www.linkedin.com/feed/update/urn:li:activity:777" in html_out

    mime_msg = build_submission_email_message(
        sender_email="rec@jpitstaffing.com",
        recipient_email="sarah@lonestar.example.com",
        subject=result["subject"],
        body=body,
        bcc_emails=["kim@jpitstaffing.com"],
        attachments=[{"filename": "resume.pdf", "content_type": "application/pdf", "data": b"%PDF-1.4"}],
    )
    assert mime_msg.is_multipart()
    content_types = {part.get_content_type() for part in mime_msg.walk()}
    assert "text/plain" in content_types
    assert "text/html" in content_types
    assert "application/pdf" in content_types


def test_single_skill_jd_backfills_minimum_core_technologies_and_deduplicates_intro():
    candidate_json = {
        "candidate": {
            "full_name": "Saksham Patel",
            "email": "patelsaksham03@example.com",
            "phone": "+1 (480) 791-6799",
            "linkedin_url": "https://www.linkedin.com/in/saksham-patel",
            "current_location": "Phoenix, AZ",
            "relocation_preference": "Yes",
            "work_authorization": "OPT",
            "availability": "Immediate",
            "total_experience": 1.5,
        },
        "professional_profile": {
            "primary_domain": "Software & Data Engineering",
            "current_job_title": "Data Engineer Intern",
            "programming_languages": ["SQL", "Python", "Java"],
            "frameworks": ["FastAPI", "React"],
            "cloud_platforms": ["AWS"],
            "databases": ["SQL", "MySQL", "PostgreSQL"],
            "tools": ["Git", "Docker"],
        },
        "employment_history": [
            {
                "job_title": "Data Engineer Intern",
                "company": "Acme Data",
                "duration": "2025",
                "responsibilities": ["Built SQL ETL pipelines in Python."],
                "technologies_used": ["SQL", "Python", "PostgreSQL", "AWS"],
            }
        ],
        "projects": [
            {
                "project_name": "Analytics Dashboard",
                "description": "End-to-end analytics app with FastAPI and MySQL.",
                "technologies": ["Python", "FastAPI", "MySQL", "Docker"],
            }
        ],
    }
    ctx = {
        "job_title": "Junior SQL Developer",
        "location": "USA",
        "recruiter_name": "E MADHU SUDHAN",
        "recruiter_email": "madhu@example.com",
        "required_skills": "SQL",
        "original_content": "Immediate Hiring | Junior SQL Developer | Required Skills: SQL",
    }
    result = generate_personalized_email(
        email_type="RECRUITER_SUBMISSION",
        tone="professional",
        opportunity_context=ctx,
        user_profile={"full_name": "Recruiter", "company_name": "JP IT Staffing", "email": "rec@jpitstaffing.com"},
        candidate_json=candidate_json,
        match_result={"matching_skills": ["SQL"], "overall_score": 80},
        sender_work_email="rec@jpitstaffing.com",
    )
    body = result["body"]
    # Intro must not repeat "SQL, SQL"
    assert "SQL, SQL" not in body
    # Both technical summary lines must include at least 4 verified technologies (JD match + resume/project backfill)
    core_line = next(line for line in body.splitlines() if "Core Languages & Frameworks:" in line)
    cloud_line = next(line for line in body.splitlines() if "Cloud, Databases & Tools:" in line)
    core_items = [x.strip() for x in core_line.split(":", 1)[1].split(",") if x.strip()]
    cloud_items = [x.strip() for x in cloud_line.split(":", 1)[1].split(",") if x.strip()]
    assert len(core_items) >= 4, core_line
    assert len(cloud_items) >= 4, cloud_line
    assert core_items[0] == "SQL"
    assert "Python" in core_items
    assert "AWS" in cloud_items
    assert "MySQL" in cloud_items


def test_search_history_persistence_duplicates_and_failed_extractions(monkeypatch, tmp_path):
    db_path = _setup_temp_app(monkeypatch, tmp_path)
    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            uid = database_manager.create_user(conn, "Alice", "alice@example.com", "hash123")
            s1 = database_manager.record_user_search(conn, uid, "Python FastAPI USA", "RECRUITMENT", {}, 0)
            s2 = database_manager.record_user_search(conn, uid, "Senior Python Remote", "RECRUITMENT", {}, 0)
    finally:
        conn.close()

    # Search 1 imports job A
    p1 = tmp_path / "batch1.json"
    p1.write_text(json.dumps([
        {
            "post_category": "JOB_REQUIREMENT",
            "is_job_requirement": True,
            "job_title": "Python FastAPI Developer",
            "company_name": "Acme USA",
            "location": ["Austin, TX"],
            "country": "USA",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:1001",
            "original_content": "Hiring Python FastAPI dev in Austin TX. hr@acme.example.com",
        }
    ]), encoding="utf-8")
    database_manager.import_records(p1, db_path, search_mode="RECRUITMENT", search_id=s1)

    # Search 2 re-encounters the same duplicate post plus a new post B
    p2 = tmp_path / "batch2.json"
    p2.write_text(json.dumps([
        {
            "post_category": "JOB_REQUIREMENT",
            "is_job_requirement": True,
            "job_title": "Python FastAPI Developer",
            "company_name": "Acme USA",
            "location": ["Austin, TX"],
            "country": "USA",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:1001",
            "original_content": "Hiring Python FastAPI dev in Austin TX. hr@acme.example.com",
        },
        {
            "post_category": "JOB_REQUIREMENT",
            "is_job_requirement": True,
            "job_title": "Backend Python Engineer",
            "company_name": "Beta USA",
            "location": ["Dallas, TX"],
            "country": "USA",
            "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:1002",
            "original_content": "Hiring Backend Python Engineer in Dallas TX. jobs@beta.example.com",
        },
    ]), encoding="utf-8")
    database_manager.import_records(p2, db_path, search_mode="RECRUITMENT", search_id=s2)

    # Also log a failed extraction separately on search 2
    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            database_manager.record_posts_to_search_history(
                conn,
                search_id=s2,
                user_id=uid,
                posts=[{
                    "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:9999",
                    "original_content": "Malformed post",
                    "error": "Gemini JSON parse failed",
                }],
                search_mode="RECRUITMENT",
                extraction_status="FAILED",
            )
    finally:
        conn.close()

    # Reopen connection (simulating app restart / refresh)
    conn2 = database_manager.connect_database(db_path)
    try:
        # Earlier search's job_requirements.search_id must NOT be stolen by search 2
        orig_job = conn2.execute(
            "SELECT search_id FROM job_requirements WHERE job_title = 'Python FastAPI Developer'"
        ).fetchone()
        assert orig_job["search_id"] == s1

        history = get_user_search_history(conn2, uid, limit=20)
        by_id = {h["search_id"]: h for h in history}
        assert len(by_id[s1]["posts"]) == 1
        assert len(by_id[s2]["posts"]) == 2
        assert by_id[s2]["failed_count"] == 1
        assert by_id[s2]["failed_posts"][0]["error_message"] == "Gemini JSON parse failed"
    finally:
        conn2.close()


def test_search_history_removes_post_only_after_successful_email_draft(monkeypatch, tmp_path):
    db_path = _setup_temp_app(monkeypatch, tmp_path)
    client = TestClient(recruitiq_app.app)
    csrf = _register_and_login(client, "User One", "user1@jpitstaffing.com")

    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            uid = conn.execute("SELECT user_id FROM users WHERE email = 'user1@jpitstaffing.com'").fetchone()[0]
            sid = database_manager.record_user_search(conn, uid, "Python USA", "RECRUITMENT", {}, 2)
            j_ok = database_manager.insert_job(conn, {
                "job_title": "Python Engineer",
                "company_name": "GoodRecruit LLC",
                "location": ["Austin, TX"],
                "country": "USA",
                "required_skills": ["Python"],
            }, "url:j_ok", search_id=sid)
            r_ok = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Jane Doe",
                "recruiter_company": "GoodRecruit LLC",
                "recruiter_email": ["jane@goodrecruit.example.com"],
            })
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j_ok, r_ok))
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, search_id, post_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j_ok", sid, "https://www.linkedin.com/feed/update/urn:li:activity:2001", "Python role in Austin TX. jane@goodrecruit.example.com", j_ok),
            )
            database_manager.upsert_search_history_post(
                conn,
                search_id=sid,
                user_id=uid,
                post={
                    "job_title": "Python Engineer",
                    "company_name": "GoodRecruit LLC",
                    "location": "Austin, TX",
                    "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:2001",
                    "original_content": "Python role in Austin TX. jane@goodrecruit.example.com",
                },
                source_key="url:j_ok",
                job_id=j_ok,
                extraction_status="SAVED",
            )

            j_no_email = database_manager.insert_job(conn, {
                "job_title": "Python Engineer No Email",
                "company_name": "NoEmail Corp",
                "location": ["Dallas, TX"],
                "country": "USA",
                "required_skills": ["Python"],
            }, "url:j_no_email", search_id=sid)
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, search_id, post_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j_no_email", sid, "https://www.linkedin.com/feed/update/urn:li:activity:2002", "Python role in Dallas TX. DM only.", j_no_email),
            )
            database_manager.upsert_search_history_post(
                conn,
                search_id=sid,
                user_id=uid,
                post={
                    "job_title": "Python Engineer No Email",
                    "company_name": "NoEmail Corp",
                    "location": "Dallas, TX",
                    "post_url": "https://www.linkedin.com/feed/update/urn:li:activity:2002",
                    "original_content": "Python role in Dallas TX. DM only.",
                },
                source_key="url:j_no_email",
                job_id=j_no_email,
                extraction_status="SAVED",
            )
    finally:
        conn.close()

    # 1. Both posts appear initially
    h0 = client.get("/api/search-history").json()["items"][0]
    assert {p["job_id"] for p in h0["posts"]} == {j_ok, j_no_email}

    # 2. Viewing and selecting NEVER remove posts
    act_ok = client.post(f"/api/jobs/{j_ok}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "VIEWED", "search_id": sid}).json()["activity"]["activity_id"]
    act_ok = client.post(f"/api/jobs/{j_ok}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED", "search_id": sid}).json()["activity"]["activity_id"]
    act_no_email = client.post(f"/api/jobs/{j_no_email}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED", "search_id": sid}).json()["activity"]["activity_id"]
    h1 = client.get("/api/search-history").json()["items"][0]
    assert {p["job_id"] for p in h1["posts"]} == {j_ok, j_no_email}

    # 3. Failed draft (missing email) MUST retain the post in Search History with FAILED draft status
    fail_gen = client.post("/api/email/drafts/generate", headers={"X-CSRF-Token": csrf}, json={
        "activity_type": "JOB",
        "activity_ids": [act_no_email],
    })
    assert fail_gen.status_code == 200
    assert fail_gen.json()["drafts"] == []
    assert len(fail_gen.json()["missing_email"]) == 1

    h2 = client.get("/api/search-history").json()["items"][0]
    assert {p["job_id"] for p in h2["posts"]} == {j_ok, j_no_email}
    no_email_post = next(p for p in h2["posts"] if p["job_id"] == j_no_email)
    assert no_email_post["draft_status"] == "FAILED"

    # 4. Successful draft removes ONLY j_ok; j_no_email stays
    ok_gen = client.post("/api/email/drafts/generate", headers={"X-CSRF-Token": csrf}, json={
        "activity_type": "JOB",
        "activity_ids": [act_ok],
    })
    assert ok_gen.status_code == 200
    assert len(ok_gen.json()["drafts"]) == 1

    h3 = client.get("/api/search-history").json()["items"][0]
    assert {p["job_id"] for p in h3["posts"]} == {j_no_email}
    assert h3["drafted_count"] == 1

    # 5. include_drafted=true still retrieves both for audit
    h4 = client.get("/api/search-history?include_drafted=true").json()["items"][0]
    assert {p["job_id"] for p in h4["posts"]} == {j_ok, j_no_email}
