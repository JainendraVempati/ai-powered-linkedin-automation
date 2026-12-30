import base64
import io
import json
import sys
from email import message_from_bytes
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as recruitiq_app
from modules import ai_manager, database_manager, filtering
from modules.auth.auth_manager import login_rate_limiter, register_rate_limiter
from modules.email import gmail_service, outreach_service
from modules.services import resume_service


def _sample_resume_docx() -> bytes:
    doc = Document()
    doc.add_paragraph("Aarav Mehta")
    doc.add_paragraph("aarav.mehta@example.com | +1-512-555-0199 | Austin, TX")
    doc.add_paragraph("https://www.linkedin.com/in/aarav-mehta-dev")
    doc.add_paragraph("Senior Python & Cloud Engineer with 7 years of experience.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_usa_only_job_filtering_and_any_age_acceptance():
    # US state / city / territory / US-restricted remote -> ACCEPT
    assert filtering.is_usa_job({"job_title": "Java C2C", "location": ["Austin, TX"], "country": "USA"}) is True
    assert filtering.is_usa_job({"job_title": "Cloud Eng", "location": ["San Juan, Puerto Rico"]}) is True
    assert filtering.is_usa_job({
        "job_title": "Python Developer",
        "work_mode": "REMOTE",
        "original_content": "100% Remote (US Only). Applicants must be based in the United States.",
    }) is True

    # International / worldwide remote / US HQ hiring abroad -> REJECT
    assert filtering.is_usa_job({"job_title": "Java Dev", "location": ["Bengaluru, India"], "country": "India"}) is False
    assert filtering.is_usa_job({"job_title": "Python Dev", "location": ["Toronto, Canada"], "country": "Canada"}) is False
    assert filtering.is_usa_job({"job_title": "Backend Dev", "location": ["London, UK"], "country": "UK"}) is False
    assert filtering.is_usa_job({
        "job_title": "Full Stack Engineer",
        "work_mode": "REMOTE",
        "original_content": "Remote - Worldwide, work from anywhere across EMEA and APAC.",
    }) is False
    assert filtering.is_usa_job({
        "job_title": "Python Engineer",
        "original_content": "We are a US-headquartered company hiring in Bangalore, India. Location: Bangalore.",
    }) is False

    # Any-age recruitment post (e.g. 2 years old) -> KEPT in filter_recruitment_post / run_filtering
    old_post = {
        "post_category": "JOB_REQUIREMENT",
        "is_job_requirement": True,
        "job_title": "Senior Python C2C Developer",
        "location": ["Dallas, TX"],
        "country": "USA",
        "date_text": "2y •",
        "original_content": "Hiring Senior Python C2C Developer in Dallas, TX.",
    }
    filtering.filter_recruitment_post(old_post)
    assert old_post["relevance_status"] == "RELEVANT_JOB"
    assert old_post["usa_location_status"] == "USA_ELIGIBLE"


def test_standard_candidate_json_missing_fields_and_date_verification():
    extracted = {
        "full_name": "Aarav Mehta",
        "email": "aarav.mehta@example.com",
        "phone": "+1-512-555-0199",
        "linkedin_url": "https://www.linkedin.com/in/aarav-mehta-dev",
        "location": "Austin, TX",
        "summary": "Senior Python & AWS engineer.",
        "current_job_title": "Senior Python Developer",
        "previous_job_titles": ["Python Developer"],
        "primary_domain": "Backend Engineering",
        "secondary_domains": ["Cloud Infrastructure"],
        "skills": ["Python", "FastAPI", "AWS", "PostgreSQL", "Docker", "Cobol"],
        "programming_languages": ["Python"],
        "frameworks": ["FastAPI"],
        "cloud_platforms": ["AWS"],
        "databases": ["PostgreSQL"],
        "tools": ["Docker"],
        "total_experience_years": 7.0,
        "current_employer": "Apex Tech LLC",
        "experience": [
            {"role": "Senior Python Developer", "company": "Apex Tech LLC", "duration": "2021 - Present"},
            {"role": "Python Developer", "company": "Beta Corp", "duration": "2019 - 2022"},
        ],
    }
    cj = resume_service.build_standard_candidate_json(extracted, filename="aarav.docx")
    assert set(cj.keys()) == {"candidate", "professional_profile", "experience_analysis", "metadata"}
    assert cj["candidate"]["relocation_preference"] is None
    assert cj["candidate"]["work_authorization"] is None
    assert cj["candidate"]["availability"] is None
    assert cj["candidate"]["employer_email"] is None
    assert cj["candidate"]["employer_phone"] is None

    missing = cj["metadata"]["missing_fields"]
    for f in ("relocation_preference", "work_authorization", "availability", "employer_email", "employer_phone"):
        assert f in missing

    # Overlapping dates 2019-2022 and 2021-Present flagged for verification
    assert any("overlapping_dates" in note for note in cj["metadata"]["requires_verification"])


def test_end_to_end_c2c_workflow_resume_match_draft_bcc_and_send(tmp_path, monkeypatch):
    db_path = tmp_path / "c2c_e2e.db"
    monkeypatch.setenv("RECRUITIQ_DB_PATH", str(db_path))
    monkeypatch.setattr(recruitiq_app, "DB", db_path)
    monkeypatch.setattr(resume_service, "RESUMES_DIR", tmp_path / "resumes")
    monkeypatch.setattr(outreach_service, "ATTACHMENTS_DIR", tmp_path / "attachments")
    monkeypatch.setenv("RECRUITIQ_MANDATORY_BCC", "group1@jpitstaffing.com, group2@jpitstaffing.com")
    recruitiq_app._migrated_dbs.clear()
    login_rate_limiter.reset()
    register_rate_limiter.reset()

    monkeypatch.setattr(
        resume_service,
        "parse_resume_with_openrouter",
        lambda raw_text: (
            {
                "full_name": "Aarav Mehta",
                "email": "aarav.mehta@example.com",
                "phone": "+1-512-555-0199",
                "linkedin_url": "https://www.linkedin.com/in/aarav-mehta-dev",
                "location": "Austin, TX",
                "summary": "Senior Python & AWS engineer with FastAPI and PostgreSQL expertise.",
                "current_job_title": "Senior Python Developer",
                "previous_job_titles": ["Software Engineer"],
                "primary_domain": "Backend Engineering",
                "secondary_domains": ["Cloud"],
                "skills": ["Python", "FastAPI", "AWS", "PostgreSQL", "Docker", "Kubernetes"],
                "programming_languages": ["Python"],
                "frameworks": ["FastAPI"],
                "cloud_platforms": ["AWS"],
                "databases": ["PostgreSQL"],
                "tools": ["Docker", "Kubernetes"],
                "total_experience_years": 7.0,
                "current_employer": "Apex Tech LLC",
                "experience": [{"role": "Senior Python Developer", "company": "Apex Tech LLC", "duration": "2020 - Present"}],
                "education": [{"degree": "B.Tech CS", "institution": "State University", "year": "2018"}],
                "projects": [],
                "certifications": ["AWS Solutions Architect"],
                "languages": ["English"],
                "links": ["https://www.linkedin.com/in/aarav-mehta-dev"],
                "preferred_roles": ["Python C2C Developer"],
            },
            "openrouter/free",
        ),
    )

    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            # Seed 2 USA jobs + 1 non-USA job
            usa_jd_1 = "Looking for Senior Python FastAPI Developer with AWS and PostgreSQL in Dallas, TX (C2C)."
            usa_jd_2 = "Hiring Cloud Platform Engineer with Kubernetes, Docker, and AWS. Remote US Only."
            india_jd = "Hiring Python Developer in Bengaluru, India. Onsite."

            j1 = database_manager.insert_job(conn, {
                "job_title": "Senior Python FastAPI Developer",
                "company_name": "LoneStar Systems",
                "required_skills": ["Python", "FastAPI", "AWS", "PostgreSQL"],
                "location": ["Dallas, TX"],
                "country": "USA",
                "work_mode": "ONSITE",
                "contract_type": ["C2C"],
            }, "url:j1")
            j2 = database_manager.insert_job(conn, {
                "job_title": "Cloud Platform Engineer",
                "company_name": "SkyGrid Inc",
                "required_skills": ["AWS", "Docker", "Kubernetes"],
                "location": ["Remote - US Only"],
                "country": "USA",
                "work_mode": "REMOTE",
                "contract_type": ["C2C"],
            }, "url:j2")
            j3 = database_manager.insert_job(conn, {
                "job_title": "Python Developer",
                "company_name": "BangTech",
                "required_skills": ["Python"],
                "location": ["Bengaluru, India"],
                "country": "India",
                "work_mode": "ONSITE",
            }, "url:j3")

            r1 = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Sarah Jenkins",
                "recruiter_company": "LoneStar Systems",
                "recruiter_email": ["sarah@lonestar.example.com"],
            })
            r2 = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Mark Davis",
                "recruiter_company": "SkyGrid Inc",
                "recruiter_email": ["mark@skygrid.example.com"],
            })
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j1, r1))
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j2, r2))

            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j1", "https://www.linkedin.com/feed/update/urn:li:activity:111", usa_jd_1, j1),
            )
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j2", "https://www.linkedin.com/feed/update/urn:li:activity:222", usa_jd_2, j2),
            )
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j3", "https://www.linkedin.com/feed/update/urn:li:activity:333", india_jd, j3),
            )
    finally:
        conn.close()

    client = TestClient(recruitiq_app.app)
    client.post("/api/auth/register", json={
        "full_name": "JP Recruiter",
        "email": "recruiter@jpitstaffing.com",
        "password": "StrongPassword2026!",
        "confirm_password": "StrongPassword2026!",
        "accepted_terms": True,
        "company_name": "JP IT Staffing",
        "designation": "Technical Recruiter",
        "phone": "+1-512-555-0100",
    })
    client.post("/api/auth/login", json={
        "email": "recruiter@jpitstaffing.com",
        "password": "StrongPassword2026!",
    })
    csrf = client.cookies.get("recruitiq_csrf")

    # 1. Upload resume
    up = client.post("/api/resume/upload", headers={"X-CSRF-Token": csrf}, json={
        "filename": "Aarav_Mehta_Resume.docx",
        "data_base64": base64.b64encode(_sample_resume_docx()).decode("ascii"),
    })
    assert up.status_code == 200
    assert "work_authorization" in up.json()["resume"]["missing_fields"]

    # 2. Consultant confirms missing mandatory fields
    upd = client.put("/api/resume/candidate-details", headers={"X-CSRF-Token": csrf}, json={
        "relocation_preference": "Yes",
        "work_authorization": "H1B",
        "availability": "Immediate",
        "employer_email": "bench@apextech.example.com",
        "employer_phone": "+1-512-555-0188",
    })
    assert upd.status_code == 200
    assert upd.json()["resume"]["missing_fields"] == []

    # 3. Verify /api/jobs strictly returns USA-only jobs (excludes j3 in India)
    api_jobs = client.get("/api/jobs").json()
    assert {j["id"] for j in api_jobs} == {j1, j2}

    # Match candidate against jobs (India job must be rejected before matching)
    match_res = client.post("/api/resume/match-jobs", headers={"X-CSRF-Token": csrf}, json={"use_ai": False})
    assert match_res.status_code == 200
    mdata = match_res.json()
    assert mdata["matched_count"] == 2
    assert mdata["rejected_non_usa_count"] == 1
    assert mdata["rejected_non_usa"][0]["job_id"] == j3

    # 4. Select both USA jobs and generate separate customized drafts
    a1 = client.post(f"/api/jobs/{j1}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED"}).json()["activity"]["activity_id"]
    a2 = client.post(f"/api/jobs/{j2}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED"}).json()["activity"]["activity_id"]

    gen = client.post("/api/email/drafts/generate", headers={"X-CSRF-Token": csrf}, json={
        "activity_type": "JOB",
        "activity_ids": [a1, a2],
    })
    assert gen.status_code == 200
    drafts = gen.json()["drafts"]
    assert len(drafts) == 2

    d1 = next(d for d in drafts if d["recipient_email"] == "sarah@lonestar.example.com")
    assert d1["subject"] == "Candidate Submission – Senior Python FastAPI Developer – Aarav Mehta"
    assert "Dear Sarah Jenkins," in d1["body"]
    assert "CANDIDATE SUBMISSION DETAILS:" in d1["body"]
    assert "Work Authorization: H1B" in d1["body"]
    assert usa_jd_1 in d1["body"]
    assert "https://www.linkedin.com/feed/update/urn:li:activity:111" in d1["body"]
    assert "JP IT Staffing" in d1["body"]

    # Resume is auto-attached
    atts = client.get(f"/api/email/drafts/{d1['draft_id']}/attachments").json()["items"]
    assert len(atts) == 1
    assert atts[0]["filename"] == "Aarav_Mehta_Resume.docx"

    # 5. Connect JP IT Staffing work Gmail account, approve draft, and verify BCC-only send
    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            uid = conn.execute("SELECT user_id FROM users WHERE email = 'recruiter@jpitstaffing.com'").fetchone()[0]
            acc = outreach_service.save_connected_gmail_account(
                conn,
                user_id=uid,
                email_address="submissions@jpitstaffing.com",
                credentials={"access_token": "tok-jpit", "refresh_token": "ref-jpit"},
            )
    finally:
        conn.close()

    captured: dict = {}

    def _fake_post(url, headers=None, json=None, **kwargs):
        captured["url"] = url
        captured["raw"] = json["raw"]

        class _Resp:
            def raise_for_status(self):
                return None

            def json(self):
                return {"id": "msg-c2c-1", "threadId": "thr-c2c-1"}

        return _Resp()

    monkeypatch.setattr(gmail_service.httpx.Client, "post", lambda self, url, **kw: _fake_post(url, **kw))

    assert client.post(f"/api/email/drafts/{d1['draft_id']}/approve", headers={"X-CSRF-Token": csrf}).status_code == 200
    send_res = client.post(
        f"/api/email/drafts/{d1['draft_id']}/send",
        headers={"X-CSRF-Token": csrf},
        json={"account_id": acc["account_id"]},
    )
    assert send_res.status_code == 200

    raw_bytes = base64.urlsafe_b64decode(captured["raw"].encode("ascii"))
    mime_msg = message_from_bytes(raw_bytes)
    assert mime_msg["From"] == "submissions@jpitstaffing.com"
    assert mime_msg["To"] == "sarah@lonestar.example.com"
    assert mime_msg["Cc"] is None
    assert "group1@jpitstaffing.com" in (mime_msg["Bcc"] or "")
    assert "group2@jpitstaffing.com" in (mime_msg["Bcc"] or "")
    assert "aarav.mehta@example.com" not in (mime_msg["From"] or "")


def test_current_search_scoping_and_experience_filtering(tmp_path, monkeypatch):
    db_path = tmp_path / "exp_scope.db"
    monkeypatch.setenv("RECRUITIQ_DB_PATH", str(db_path))
    monkeypatch.setattr(recruitiq_app, "DB", db_path)
    monkeypatch.setattr(resume_service, "RESUMES_DIR", tmp_path / "resumes")
    monkeypatch.setattr(recruitiq_app, "run_pipeline", lambda *a, **kw: None)
    recruitiq_app._migrated_dbs.clear()
    login_rate_limiter.reset()
    register_rate_limiter.reset()

    monkeypatch.setattr(
        resume_service,
        "parse_resume_with_openrouter",
        lambda raw_text: (
            {
                "full_name": "Junior Dev",
                "email": "junior@example.com",
                "phone": "+1-512-555-0111",
                "location": "Austin, TX",
                "skills": ["Java", "Spring Boot"],
                "total_experience_years": 1.5,
            },
            "openrouter/free",
        ),
    )

    client = TestClient(recruitiq_app.app)
    client.post("/api/auth/register", json={
        "full_name": "Scope Tester",
        "email": "scope@jpitstaffing.com",
        "password": "StrongPassword2026!",
        "confirm_password": "StrongPassword2026!",
        "accepted_terms": True,
    })
    client.post("/api/auth/login", json={
        "email": "scope@jpitstaffing.com",
        "password": "StrongPassword2026!",
    })
    csrf = client.cookies.get("recruitiq_csrf")

    # Upload resume with 1.5 years of experience
    up = client.post("/api/resume/upload", headers={"X-CSRF-Token": csrf}, json={
        "filename": "Junior_Dev.docx",
        "data_base64": base64.b64encode(_sample_resume_docx()).decode("ascii"),
    })
    assert up.status_code == 200
    assert up.json()["resume"]["total_experience_years"] == 1.5

    # Run two searches: first Python/MLOps, then Java Developers
    s1 = client.post("/api/search", headers={"X-CSRF-Token": csrf}, json={
        "query": "MLOps Python Engineer", "run_linkedin": True, "mode_hint": "recruitment",
    }).json()["search_id"]
    s2 = client.post("/api/search", headers={"X-CSRF-Token": csrf}, json={
        "query": "Java Developers", "run_linkedin": True, "mode_hint": "recruitment",
    }).json()["search_id"]

    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            j_mlops = database_manager.insert_job(conn, {
                "job_title": "MLOps Engineer",
                "required_skills": ["Python", "Docker"],
                "location": ["USA"],
                "country": "USA",
            }, "url:mlops", search_id=s1)
            j_java_senior = database_manager.insert_job(conn, {
                "job_title": "Java Scala Developer",
                "required_skills": ["Java", "Spring Boot"],
                "experience": "8+ Years",
                "location": ["Plano, TX"],
                "country": "USA",
            }, "url:java8", search_id=s2)
            j_java_ok = database_manager.insert_job(conn, {
                "job_title": "Java Developer",
                "required_skills": ["Java", "Spring Boot"],
                "location": ["Charlotte, NC"],
                "country": "USA",
            }, "url:java_ok", search_id=s2)
            j_java_1yr = database_manager.insert_job(conn, {
                "job_title": "Junior Java Developer",
                "required_skills": ["Java"],
                "experience": "1+ years",
                "location": ["Austin, TX"],
                "country": "USA",
            }, "url:java_1yr", search_id=s2)
    finally:
        conn.close()

    # /api/jobs should ONLY return jobs from latest search (s2 = Java Developers)
    # AND exclude 8+ Years since candidate has 1.5 years experience
    visible_ids = {j["id"] for j in client.get("/api/jobs").json()}
    assert j_mlops not in visible_ids
    assert j_java_senior not in visible_ids
    assert visible_ids == {j_java_ok, j_java_1yr}

    # Matching also rejects 8+ Years job
    mres = client.post("/api/resume/match-jobs", headers={"X-CSRF-Token": csrf}, json={"use_ai": False}).json()
    matched_ids = {m["job_id"] for m in mres["matches"]}
    assert j_java_senior not in matched_ids
    assert j_java_ok in matched_ids
    assert j_java_1yr in matched_ids


def test_query_engine_defaults_recruitment_location_to_usa(monkeypatch):
    from modules import query_engine

    monkeypatch.setattr(
        query_engine,
        "call_qwen",
        lambda prompt: {
            "search_mode": "RECRUITMENT",
            "workflow_mode": "GENERAL_RECRUITMENT",
            "search_intent": "Find Java Developers",
            "target_roles": ["Java Developer"],
            "required_skills": ["Java"],
            "location": {"country": None, "regions": [], "raw_text": None},
            "search_queries": [],
            "needs_clarification": True,
            "clarification_reason": "Location is missing.",
        },
    )
    res = query_engine.analyze_query("Java Developers")
    assert res is not None
    assert res["needs_clarification"] is False
    assert res["location"]["country"] == "USA"
    assert len(res["search_queries"]) >= 1
    assert any("usa" in q.lower() for q in res["search_queries"])


def test_gmail_smtp_bcc_hidden_preview_pdf_and_error_handling(tmp_path, monkeypatch):
    import smtplib

    db_path = tmp_path / "smtp_bcc.db"
    monkeypatch.setenv("RECRUITIQ_DB_PATH", str(db_path))
    monkeypatch.setattr(recruitiq_app, "DB", db_path)
    monkeypatch.setattr(resume_service, "RESUMES_DIR", tmp_path / "resumes")
    monkeypatch.setattr(outreach_service, "ATTACHMENTS_DIR", tmp_path / "attachments")
    monkeypatch.setenv("SMTP_EMAIL", "jai9262025@gmail.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "test-app-password-not-real")
    monkeypatch.setenv("BCC_EMAIL_1", "kim@jpitstaffing.com")
    monkeypatch.setenv("BCC_EMAIL_2", "joyal@jpitstaffing.com")
    monkeypatch.delenv("RECRUITIQ_MANDATORY_BCC", raising=False)
    recruitiq_app._migrated_dbs.clear()
    login_rate_limiter.reset()
    register_rate_limiter.reset()

    monkeypatch.setattr(
        resume_service,
        "parse_resume_with_openrouter",
        lambda raw_text: (
            {
                "full_name": "Saksham Patel",
                "email": "Patsaksham03@gmail.com",
                "phone": "+1 (480) 791-6799",
                "linkedin_url": "https://www.linkedin.com/in/saksham-patel-2246731ab",
                "location": "Tempe, Arizona",
                "relocation_preference": "Yes",
                "work_authorization": "Currently authorized for part-time on-campus work and internships; expects full-time work authorization after graduation in December 2026.",
                "availability": "Available for internships",
                "total_experience_years": 1.5,
                "primary_domain": "Software & Data Engineering",
                "current_job_title": "Software Developer Intern",
                "skills": ["Python", "Java", "SQL", "Git", "Docker", "AWS"],
                "programming_languages": ["Python", "Java"],
                "frameworks": ["FastAPI"],
                "cloud_platforms": ["AWS"],
                "databases": ["SQL"],
                "tools": ["Git", "Docker"],
            },
            "openrouter/free",
        ),
    )

    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            jd_text = (
                "Hiring Python Developer Intern in Tempe, AZ. "
                "Skills: Python, FastAPI, SQL, AWS, Docker. "
                "Contact: alex.recruiter@techcorp.example.com or +1-480-555-0192. #hiring #python"
            )
            j1 = database_manager.insert_job(conn, {
                "job_title": "Python Developer Intern",
                "company_name": "TechCorp USA",
                "required_skills": ["Python", "FastAPI", "SQL", "AWS", "Docker"],
                "location": ["Tempe, AZ"],
                "country": "USA",
                "employment_type": "Internship",
            }, "url:py_intern")
            r1 = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Alex Morgan",
                "recruiter_company": "TechCorp USA",
                "recruiter_email": ["alex.recruiter@techcorp.example.com"],
                "recruiter_phone": ["+1-480-555-0192"],
            })
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j1, r1))
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:py_intern", "https://www.linkedin.com/feed/update/urn:li:activity:999", jd_text, j1),
            )
    finally:
        conn.close()

    client = TestClient(recruitiq_app.app)
    client.post("/api/auth/register", json={
        "full_name": "Saksham",
        "email": "saksham@jpitstaffing.com",
        "password": "StrongPassword2026!",
        "confirm_password": "StrongPassword2026!",
        "accepted_terms": True,
        "company_name": "JP IT Staffing",
    })
    client.post("/api/auth/login", json={
        "email": "saksham@jpitstaffing.com",
        "password": "StrongPassword2026!",
    })
    csrf = client.cookies.get("recruitiq_csrf")

    # Upload Saksham's actual PDF resume from data/resumes (or fallback to sample DOCX)
    real_pdf = PROJECT_ROOT / "data" / "resumes" / "u2_2c79d7dafca44c3f92b903ca83a6aeb5_Saksham_Patel_Resume.docx.pdf"
    pdf_bytes = real_pdf.read_bytes()
    up = client.post("/api/resume/upload", headers={"X-CSRF-Token": csrf}, json={
        "filename": "Saksham_Patel_Resume.docx.pdf",
        "data_base64": base64.b64encode(pdf_bytes).decode("ascii"),
    })
    assert up.status_code == 200

    act_id = client.post(f"/api/jobs/{j1}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED"}).json()["activity"]["activity_id"]
    gen = client.post("/api/email/drafts/generate", headers={"X-CSRF-Token": csrf}, json={
        "activity_type": "JOB",
        "activity_ids": [act_id],
    })
    assert gen.status_code == 200
    draft = gen.json()["drafts"][0]
    draft_id = draft["draft_id"]

    # Verify exact subject, body, and hidden BCC
    assert draft["subject"] == "Candidate Submission – Python Developer Intern – Saksham Patel"
    assert "Dear Alex Morgan," in draft["body"]
    assert "Core Languages & Frameworks: Python, FastAPI" in draft["body"]
    assert "Cloud, Databases & Tools:" in draft["body"]
    assert "AWS" in draft["body"] and "SQL" in draft["body"] and "Docker" in draft["body"]
    assert "Recruiter Phone: +1-480-555-0192" in draft["body"]
    assert "kim@jpitstaffing.com" not in draft["body"]
    assert "joyal@jpitstaffing.com" not in draft["body"]
    assert jd_text in draft["body"]

    # Verify preview endpoint
    prev = client.get(f"/api/email/drafts/{draft_id}/preview")
    assert prev.status_code == 200
    pdata = prev.json()
    assert pdata["recruiter_name"] == "Alex Morgan"
    assert pdata["recruiter_email"] == "alex.recruiter@techcorp.example.com"
    assert pdata["bcc_emails"] == ["kim@jpitstaffing.com", "joyal@jpitstaffing.com"]
    assert pdata["attachment_filenames"] == ["Saksham_Patel_Resume.pdf"]
    assert pdata["ready_to_send"] is True

    # Approve draft
    assert client.post(f"/api/email/drafts/{draft_id}/approve", headers={"X-CSRF-Token": csrf}).status_code == 200

    # Verify SMTP send_message strips Bcc from transmitted headers while keeping both BCCs in envelope
    sent_records = []

    class _FakeSMTP:
        def __init__(self, host, port):
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def ehlo(self):
            return (250, b"OK")

        def starttls(self, context=None):
            return (220, b"Ready")

        def login(self, user, password):
            sent_records.append(("login", user))
            return (235, b"OK")

        def send_message(self, msg, from_addr=None, to_addrs=None):
            # Simulate smtplib.SMTP.send_message: strip Bcc/Resent-Bcc from transmitted copy
            wire_copy = message_from_bytes(msg.as_bytes())
            del wire_copy["Bcc"]
            del wire_copy["Resent-Bcc"]
            sent_records.append(("send", from_addr, list(to_addrs or []), wire_copy))
            return {}

    monkeypatch.setattr(gmail_service.smtplib, "SMTP", lambda host, port, timeout=30: _FakeSMTP(host, port))

    send_res = client.post(
        f"/api/email/drafts/{draft_id}/send",
        headers={"X-CSRF-Token": csrf},
        json={},
    )
    assert send_res.status_code == 200
    assert send_res.json()["already_sent"] is False

    send_tuple = next(r for r in sent_records if r[0] == "send")
    _, from_addr, to_addrs, wire_msg = send_tuple
    assert from_addr == "jai9262025@gmail.com"
    assert to_addrs == [
        "alex.recruiter@techcorp.example.com",
        "kim@jpitstaffing.com",
        "joyal@jpitstaffing.com",
    ]
    assert wire_msg["To"] == "alex.recruiter@techcorp.example.com"
    assert wire_msg["Cc"] is None
    assert wire_msg["Bcc"] is None  # Hidden from recruiter!
    att_names = [p.get_filename() for p in wire_msg.walk() if p.get_filename()]
    assert att_names == ["Saksham_Patel_Resume.pdf"]

    # Verify Gmail sending-limit error does NOT retry and returns 429
    class _LimitSMTP(_FakeSMTP):
        calls = 0

        def send_message(self, msg, from_addr=None, to_addrs=None):
            _LimitSMTP.calls += 1
            raise smtplib.SMTPDataError(550, b"5.4.5 Daily user sending quota exceeded.")

    act_id_2 = client.post(f"/api/jobs/{j1}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED"}).json()["activity"]["activity_id"]
    # Clear suppression for test of sending-limit on a fresh draft
    conn = database_manager.connect_database(db_path)
    with conn:
        conn.execute("DELETE FROM email_suppression")
    conn.close()
    d2_id = client.post("/api/email/drafts/generate", headers={"X-CSRF-Token": csrf}, json={
        "activity_type": "JOB",
        "activity_ids": [act_id_2],
    }).json()["drafts"][0]["draft_id"]
    client.post(f"/api/email/drafts/{d2_id}/approve", headers={"X-CSRF-Token": csrf})
    monkeypatch.setattr(gmail_service.smtplib, "SMTP", lambda host, port, timeout=30: _LimitSMTP(host, port))
    limit_res = client.post(f"/api/email/drafts/{d2_id}/send", headers={"X-CSRF-Token": csrf}, json={})
    assert limit_res.status_code == 429
    assert _LimitSMTP.calls == 1  # No automatic retries!


def test_jobs_ignore_post_age_filter_by_experience_and_hide_only_sent_job(tmp_path, monkeypatch):
    db_path = tmp_path / "age_exp_sent.db"
    monkeypatch.setenv("RECRUITIQ_DB_PATH", str(db_path))
    monkeypatch.setattr(recruitiq_app, "DB", db_path)
    monkeypatch.setattr(resume_service, "RESUMES_DIR", tmp_path / "resumes")
    monkeypatch.setattr(recruitiq_app, "run_pipeline", lambda *a, **kw: None)
    recruitiq_app._migrated_dbs.clear()
    login_rate_limiter.reset()
    register_rate_limiter.reset()

    monkeypatch.setattr(
        resume_service,
        "parse_resume_with_openrouter",
        lambda raw_text: (
            {
                "full_name": "Saksham Patel",
                "email": "Patsaksham03@gmail.com",
                "location": "Tempe, AZ",
                "skills": ["Java", "Python", "SQL"],
                "total_experience_years": 1.5,
            },
            "openrouter/free",
        ),
    )

    client = TestClient(recruitiq_app.app)
    client.post("/api/auth/register", json={
        "full_name": "Saksham",
        "email": "saksham@jpitstaffing.com",
        "password": "StrongPassword2026!",
        "confirm_password": "StrongPassword2026!",
        "accepted_terms": True,
    })
    client.post("/api/auth/login", json={
        "email": "saksham@jpitstaffing.com",
        "password": "StrongPassword2026!",
    })
    csrf = client.cookies.get("recruitiq_csrf")

    client.post("/api/resume/upload", headers={"X-CSRF-Token": csrf}, json={
        "filename": "Saksham.docx",
        "data_base64": base64.b64encode(_sample_resume_docx()).decode("ascii"),
    })

    s1 = client.post("/api/search", headers={"X-CSRF-Token": csrf}, json={
        "query": "Java Developer", "run_linkedin": True, "mode_hint": "recruitment",
    }).json()["search_id"]
    s2 = client.post("/api/search", headers={"X-CSRF-Token": csrf}, json={
        "query": "Java Developer", "run_linkedin": True, "mode_hint": "recruitment",
    }).json()["search_id"]

    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            # Earlier search job (1y old), current search job (3y old), and 5+ yr job (should be filtered by experience)
            j_1yr = database_manager.insert_job(conn, {
                "job_title": "Java Developer",
                "required_skills": ["Java", "SQL"],
                "experience": "0-2 Years",
                "location": ["Austin, TX"],
                "country": "USA",
            }, "url:j_1yr", search_id=s1)
            j_3yr = database_manager.insert_job(conn, {
                "job_title": "Junior Java Developer",
                "required_skills": ["Java", "Spring"],
                "experience": "1+ Years",
                "location": ["Dallas, TX"],
                "country": "USA",
            }, "url:j_3yr", search_id=s2)
            j_5yr = database_manager.insert_job(conn, {
                "job_title": "Senior Java Developer",
                "required_skills": ["Java"],
                "experience": "5+ Years",
                "location": ["New York, NY"],
                "country": "USA",
            }, "url:j_5yr", search_id=s2)
            j_other = database_manager.insert_job(conn, {
                "job_title": "Java Backend Developer",
                "required_skills": ["Java", "SQL"],
                "experience": "0-2 Years",
                "location": ["Chicago, IL"],
                "country": "USA",
            }, "url:j_other", search_id=s2)

            # Same recruiter email (Person A) on BOTH j_1yr and j_3yr; different recruiter (Person B) on j_other
            r_shared = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Person A",
                "recruiter_email": ["shared@staffing.example.com"],
            })
            r_other = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Person B",
                "recruiter_email": ["other@staffing.example.com"],
            })
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j_1yr, r_shared))
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j_3yr, r_shared))
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j_other, r_other))
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, date_text, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j_1yr", "https://www.linkedin.com/posts/j1yr", "1y •", "Java Developer 0-2 years in Austin, TX", j_1yr),
            )
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, date_text, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j_3yr", "https://www.linkedin.com/posts/j3yr", "3y •", "Junior Java Developer 1+ years in Dallas, TX", j_3yr),
            )
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, date_text, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                ("url:j_other", "https://www.linkedin.com/posts/jother", "2y •", "Java Backend Developer 0-2 years in Chicago, IL", j_other),
            )
    finally:
        conn.close()

    # 1y-old, 3y-old, and 2y-old matching jobs show; 5+ yr is filtered by experience
    visible = {j["id"] for j in client.get("/api/jobs").json()}
    assert visible == {j_1yr, j_3yr, j_other}
    assert j_5yr not in visible

    # Selecting and drafting j_1yr (Person A) does NOT remove Person A from /api/jobs
    client.post(f"/api/jobs/{j_1yr}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SELECTED"})
    client.post(f"/api/jobs/{j_1yr}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "DRAFTED"})
    assert {j["id"] for j in client.get("/api/jobs").json()} == {j_1yr, j_3yr, j_other}

    # Only after SENT to Person A (shared@staffing.example.com) are Person A's results (j_1yr & j_3yr) hidden,
    # while Person B (j_other) remains visible!
    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            uid = conn.execute("SELECT user_id FROM users WHERE email = 'saksham@jpitstaffing.com'").fetchone()[0]
            conn.execute(
                "INSERT INTO email_suppression (user_id, job_id, suppressed_email, scope, reason) VALUES (?, ?, 'shared@staffing.example.com', 'JOB', 'SENT_OUTREACH')",
                (uid, j_1yr),
            )
    finally:
        conn.close()
    client.post(f"/api/jobs/{j_1yr}/activity", headers={"X-CSRF-Token": csrf}, json={"status": "SENT"})
    assert {j["id"] for j in client.get("/api/jobs").json()} == {j_other}


def test_job_apis_and_extractor_always_prefer_post_url_never_profile_url(tmp_path, monkeypatch):
    from modules import linkedin_extractor

    # Extractor helpers extract activity URN from /posts/ slugs and reject /in/ profile URLs
    urn = linkedin_extractor.extract_activity_urn(
        "https://www.linkedin.com/posts/prince-patel_java-activity-7534253856793325568-abcd/?utm_source=share"
    )
    assert urn == "urn:li:activity:7534253856793325568"
    assert linkedin_extractor.make_post_url(urn) == "https://www.linkedin.com/feed/update/urn:li:activity:7534253856793325568/"
    assert linkedin_extractor.normalize_post_url("https://www.linkedin.com/in/prince-patel-65b53b2a6/") is None
    assert (
        linkedin_extractor.normalize_post_url("https://www.linkedin.com/posts/prince-patel_java-activity-7534253856793325568-abcd")
        == "https://www.linkedin.com/posts/prince-patel_java-activity-7534253856793325568-abcd/"
    )

    db_path = tmp_path / "post_url_api.db"
    monkeypatch.setenv("RECRUITIQ_DB_PATH", str(db_path))
    monkeypatch.setattr(recruitiq_app, "DB", db_path)
    recruitiq_app._migrated_dbs.clear()
    login_rate_limiter.reset()
    register_rate_limiter.reset()

    conn = database_manager.connect_database(db_path)
    try:
        with conn:
            j1 = database_manager.insert_job(conn, {
                "job_title": "Java Developer",
                "location": ["Austin, TX"],
                "country": "USA",
            }, "urn:urn:li:activity:7534253856793325568")
            j2 = database_manager.insert_job(conn, {
                "job_title": "Python Developer",
                "location": ["Dallas, TX"],
                "country": "USA",
            }, "url:profile_only")
            r1 = database_manager.insert_recruiter(conn, {
                "recruiter_name": "Prince Patel",
                "recruiter_profile": "https://www.linkedin.com/in/prince-patel-65b53b2a6",
            })
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j1, r1))
            conn.execute("INSERT INTO job_recruiter_contacts (job_id, recruiter_id) VALUES (?, ?)", (j2, r1))
            # j1 has activity_urn with post_url=None -> API must synthesize /feed/update/urn...
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, activity_urn, linkedin_profile_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', NULL, ?, ?, 'Hiring Java Dev', ?, CURRENT_TIMESTAMP)",
                ("urn:7534253856793325568", "urn:li:activity:7534253856793325568", "https://www.linkedin.com/in/prince-patel-65b53b2a6", j1),
            )
            # j2 mistakenly had a /in/ profile URL stored in post_url -> API must filter it out (None)
            conn.execute(
                "INSERT INTO post_sources (source_key, search_mode, post_url, linkedin_profile_url, original_content, job_id, imported_at) VALUES (?, 'RECRUITMENT', ?, ?, 'Hiring Python Dev', ?, CURRENT_TIMESTAMP)",
                ("url:profile_only", "https://www.linkedin.com/in/prince-patel-65b53b2a6", "https://www.linkedin.com/in/prince-patel-65b53b2a6", j2),
            )
    finally:
        conn.close()

    client = TestClient(recruitiq_app.app)
    client.post("/api/auth/register", json={
        "full_name": "Tester",
        "email": "tester@jpitstaffing.com",
        "password": "StrongPassword2026!",
        "confirm_password": "StrongPassword2026!",
        "accepted_terms": True,
    })
    client.post("/api/auth/login", json={
        "email": "tester@jpitstaffing.com",
        "password": "StrongPassword2026!",
    })

    jobs = {j["id"]: j for j in client.get("/api/jobs").json()}
    assert jobs[j1]["post_url"] == "https://www.linkedin.com/feed/update/urn:li:activity:7534253856793325568/"
    assert jobs[j2]["post_url"] is None

    det1 = client.get(f"/api/jobs/{j1}").json()
    assert det1["job"]["post_url"] == "https://www.linkedin.com/feed/update/urn:li:activity:7534253856793325568/"
    assert det1["sources"][0]["post_url"] == "https://www.linkedin.com/feed/update/urn:li:activity:7534253856793325568/"

    det2 = client.get(f"/api/jobs/{j2}").json()
    assert det2["job"]["post_url"] is None
    assert det2["sources"][0]["post_url"] is None
