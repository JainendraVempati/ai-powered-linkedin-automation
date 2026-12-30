"""Authenticated API routes for per-user resume upload and OpenRouter AI extraction."""

from __future__ import annotations

import base64
import binascii
import os
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from modules.auth.auth_dependencies import get_auth_db, get_current_user, require_csrf
from modules.services.resume_service import (
    DEFAULT_OPENROUTER_MODEL,
    delete_user_resume,
    get_user_resume,
    list_candidate_job_matches,
    match_candidate_to_jobs,
    reparse_user_resume,
    save_and_parse_resume,
    update_candidate_details,
)

router = APIRouter(prefix="/api/resume", tags=["resume"])


class UploadResumeRequest(BaseModel):
    filename: str
    content_type: str | None = None
    data_base64: str


class CandidateDetailsUpdateRequest(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    linkedin_url: str | None = None
    current_location: str | None = None
    relocation_preference: str | None = None
    work_authorization: str | None = None
    availability: str | None = None
    total_experience: float | str | None = None
    current_employer: str | None = None
    employer_email: str | None = None
    employer_phone: str | None = None


def _openrouter_status() -> dict[str, Any]:
    return {
        "openrouter_configured": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
        "openrouter_model": os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
        or DEFAULT_OPENROUTER_MODEL,
    }


@router.get("")
def api_get_resume(
    current_user: dict[str, Any] = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    return {
        "resume": get_user_resume(conn, current_user["user_id"]),
        **_openrouter_status(),
    }


@router.post("/upload")
def api_upload_resume(
    payload: UploadResumeRequest,
    current_user: dict[str, Any] = Depends(require_csrf),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    raw_b64 = payload.data_base64.strip()
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        file_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 file payload.") from exc

    try:
        with conn:
            resume = save_and_parse_resume(
                conn,
                user_id=current_user["user_id"],
                filename=payload.filename,
                content_type=payload.content_type,
                data_bytes=file_bytes,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"success": True, "resume": resume, **_openrouter_status()}


@router.post("/reparse")
def api_reparse_resume(
    current_user: dict[str, Any] = Depends(require_csrf),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    try:
        with conn:
            resume = reparse_user_resume(conn, user_id=current_user["user_id"])
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"success": True, "resume": resume, **_openrouter_status()}


@router.put("/candidate-details")
def api_update_candidate_details(
    payload: CandidateDetailsUpdateRequest,
    current_user: dict[str, Any] = Depends(require_csrf),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    try:
        with conn:
            resume = update_candidate_details(
                conn,
                user_id=current_user["user_id"],
                updates=payload.model_dump(exclude_unset=True),
            )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"success": True, "resume": resume, **_openrouter_status()}


class MatchJobsRequest(BaseModel):
    job_ids: list[int] | None = None
    use_ai: bool = True


@router.get("/matches")
def api_list_candidate_matches(
    current_user: dict[str, Any] = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    return {"matches": list_candidate_job_matches(conn, current_user["user_id"])}


@router.post("/match-jobs")
def api_match_candidate_jobs(
    payload: MatchJobsRequest | None = None,
    current_user: dict[str, Any] = Depends(require_csrf),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    req = payload or MatchJobsRequest()
    try:
        with conn:
            result = match_candidate_to_jobs(
                conn,
                user_id=current_user["user_id"],
                job_ids=req.job_ids,
                use_ai=req.use_ai,
            )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"success": True, **result}


@router.delete("")
def api_delete_resume(
    current_user: dict[str, Any] = Depends(require_csrf),
    conn: sqlite3.Connection = Depends(get_auth_db),
):
    with conn:
        ok = delete_user_resume(conn, current_user["user_id"])
    if not ok:
        raise HTTPException(status_code=404, detail="No resume found to delete.")
    return {"success": True}
