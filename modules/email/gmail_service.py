"""Google OAuth 2.0 and Gmail API v1 client helpers."""

from __future__ import annotations

import base64
import html
import logging
import mimetypes
import os
import re
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import make_msgid, parseaddr
from typing import Any
from urllib.parse import urlencode

import httpx

logger = logging.getLogger(__name__)

_VALID_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
GMAIL_SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
GMAIL_THREAD_URL = "https://gmail.googleapis.com/gmail/v1/users/me/threads/{thread_id}"

GMAIL_SCOPES = (
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/userinfo.email",
)


class GmailConfigError(RuntimeError):
    """Raised when Google OAuth or Gmail SMTP credentials are not configured."""


class GmailSMTPConnectionError(RuntimeError):
    """Raised when connecting to Gmail SMTP fails."""


class GmailAuthError(RuntimeError):
    """Raised when Gmail SMTP authentication fails."""


class GmailSendingLimitError(RuntimeError):
    """Raised when Gmail rejects a message due to sending quota or rate limits."""


def get_google_oauth_config() -> tuple[str, str, str]:
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.environ.get(
        "GOOGLE_OAUTH_REDIRECT_URI",
        "http://localhost:8000/api/email/accounts/callback",
    ).strip()
    if not client_id or not client_secret:
        raise GmailConfigError(
            "Google OAuth is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env."
        )
    return client_id, client_secret, redirect_uri


def build_google_auth_url(state: str) -> str:
    client_id, _, redirect_uri = get_google_oauth_config()
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(GMAIL_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_tokens(code: str) -> dict[str, Any]:
    client_id, client_secret, redirect_uri = get_google_oauth_config()
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        resp.raise_for_status()
        tokens = resp.json()

        user_resp = client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )
        user_resp.raise_for_status()
        profile = user_resp.json()
        tokens["email_address"] = profile.get("email")
        if tokens.get("expires_in"):
            tokens["expires_at"] = (
                datetime.now(timezone.utc) + timedelta(seconds=int(tokens["expires_in"]) - 60)
            ).isoformat()
        return tokens


def refresh_access_token(refresh_token: str) -> dict[str, Any]:
    client_id, client_secret, _ = get_google_oauth_config()
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(
            GOOGLE_TOKEN_URL,
            data={
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
                "grant_type": "refresh_token",
            },
        )
        resp.raise_for_status()
        return resp.json()


def get_mandatory_bcc_emails() -> list[str]:
    """Return validated mandatory BCC email addresses configured via environment variables."""
    candidates: list[str] = []
    for env_key in ("BCC_EMAIL_1", "BCC_EMAIL_2"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(val)

    raw = (
        os.environ.get("RECRUITIQ_MANDATORY_BCC", "")
        or os.environ.get("MANDATORY_BCC_EMAILS", "")
    ).strip()
    if raw:
        candidates.extend(re.split(r"[,;\s]+", raw))

    out: list[str] = []
    seen: set[str] = set()
    for part in candidates:
        addr = part.strip()
        if addr and _VALID_EMAIL_RE.match(addr):
            low = addr.lower()
            if low not in seen:
                seen.add(low)
                out.append(addr)
    return out


def is_smtp_configured() -> bool:
    """Return True if SMTP_EMAIL and SMTP_APP_PASSWORD are set in the environment."""
    return bool(
        os.environ.get("SMTP_EMAIL", "").strip()
        and os.environ.get("SMTP_APP_PASSWORD", "").strip()
    )


def get_smtp_config() -> tuple[str, str, str, int]:
    """Return (smtp_email, smtp_app_password, smtp_host, smtp_port) from environment variables."""
    smtp_email = os.environ.get("SMTP_EMAIL", "").strip()
    smtp_password = os.environ.get("SMTP_APP_PASSWORD", "").strip()
    smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    try:
        smtp_port = int(os.environ.get("SMTP_PORT", "587").strip() or "587")
    except ValueError:
        smtp_port = 587
    if not smtp_email or not smtp_password:
        raise GmailConfigError(
            "Gmail SMTP is not configured. Set SMTP_EMAIL and SMTP_APP_PASSWORD in environment variables."
        )
    if not _VALID_EMAIL_RE.match(smtp_email):
        raise GmailConfigError("SMTP_EMAIL is not a valid email address.")
    return smtp_email, smtp_password, smtp_host, smtp_port


_SECTION_HEADING_RE = re.compile(r"^[A-Z0-9][A-Z0-9 &/,_-]{2,}:$")
_LABEL_VALUE_RE = re.compile(r"^([A-Za-z0-9 &/,()._-]{2,48}):\s+(.+)$")
_URL_RE = re.compile(r"(https?://[^\s<>]+)")


def _format_inline_html(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = _URL_RE.sub(
        lambda m: f'<a href="{m.group(1)}" style="color:#1d4ed8;text-decoration:underline;">{m.group(1)}</a>',
        escaped,
    )
    return escaped


def render_email_html(body: str) -> str:
    """Render structured plain-text submission emails into clean, scannable recruiter-friendly HTML."""
    lines = (body or "").splitlines()
    blocks: list[str] = []
    bullet_items: list[str] = []

    def _flush_bullets() -> None:
        if not bullet_items:
            return
        blocks.append(
            '<ul style="margin:6px 0 14px 0;padding-left:20px;line-height:1.6;">'
            + "".join(bullet_items)
            + "</ul>"
        )
        bullet_items.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            _flush_bullets()
            continue
        if line.startswith(("• ", "- ", "* ")):
            item_text = line[2:].strip()
            kv = _LABEL_VALUE_RE.match(item_text)
            if kv:
                formatted = f"<strong>{html.escape(kv.group(1))}:</strong> {_format_inline_html(kv.group(2))}"
            else:
                formatted = _format_inline_html(item_text)
            bullet_items.append(f'<li style="margin:4px 0;">{formatted}</li>')
            continue

        _flush_bullets()
        if _SECTION_HEADING_RE.match(line) or line in {
            "Recruiter Contact Information:",
            "Original LinkedIn Job Post URL:",
            "LinkedIn Author Profile URL:",
        }:
            blocks.append(
                f'<h3 style="margin:16px 0 6px 0;font-size:13px;letter-spacing:0.04em;'
                f'text-transform:uppercase;color:#0f172a;border-bottom:1px solid #e2e8f0;'
                f'padding-bottom:4px;">{html.escape(line)}</h3>'
            )
            continue

        kv = _LABEL_VALUE_RE.match(line)
        if kv and not line.startswith("http"):
            blocks.append(
                f'<p style="margin:4px 0;line-height:1.6;">'
                f'<strong>{html.escape(kv.group(1))}:</strong> {_format_inline_html(kv.group(2))}</p>'
            )
        else:
            blocks.append(
                f'<p style="margin:8px 0;line-height:1.6;">{_format_inline_html(line)}</p>'
            )

    _flush_bullets()
    inner = "\n".join(blocks)
    return (
        '<!DOCTYPE html><html><body style="margin:0;padding:16px;background:#f8fafc;'
        'font-family:Arial,Helvetica,sans-serif;font-size:14px;color:#1e293b;">'
        '<div style="max-width:720px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;'
        'border-radius:8px;padding:24px;">'
        f"{inner}"
        "</div></body></html>"
    )


def build_submission_email_message(
    *,
    sender_email: str,
    recipient_email: str,
    subject: str,
    body: str,
    bcc_emails: list[str] | None = None,
    in_reply_to: str | None = None,
    references: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    include_bcc_header: bool = True,
) -> EmailMessage:
    """Construct a MIME EmailMessage with From, To, Subject, optional Bcc, HTML alternative, and attachments."""
    msg = EmailMessage()
    msg["To"] = recipient_email.strip()
    msg["From"] = sender_email.strip()
    msg["Subject"] = subject
    msg["Message-ID"] = make_msgid(domain=sender_email.split("@", 1)[-1] if "@" in sender_email else None)
    if bcc_emails and include_bcc_header:
        clean_bcc = [
            e.strip()
            for e in bcc_emails
            if e and e.strip() and e.strip().lower() != recipient_email.strip().lower()
        ]
        if clean_bcc:
            msg["Bcc"] = ", ".join(clean_bcc)
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    if references:
        msg["References"] = references
    msg.set_content(body)
    msg.add_alternative(render_email_html(body), subtype="html")

    for att in attachments or []:
        data = att.get("data")
        filename = str(att.get("filename") or "attachment")
        if not data:
            continue
        content_type = str(att.get("content_type") or "").split(";", 1)[0].strip()
        if not content_type or "/" not in content_type:
            guessed, _ = mimetypes.guess_type(filename)
            content_type = (guessed or "application/octet-stream").split(";", 1)[0].strip()
        maintype, subtype = (p.strip() for p in content_type.split("/", 1))
        if not maintype or not subtype:
            maintype, subtype = "application", "octet-stream"
        msg.add_attachment(
            data,
            maintype=maintype,
            subtype=subtype,
            filename=filename,
        )
    return msg


def _is_sending_limit_error(code: int, message: str) -> bool:
    low = (message or "").lower()
    if code in {421, 454, 550} and any(
        kw in low for kw in ("quota", "limit", "rate", "too many", "daily", "exceeded")
    ):
        return True
    return any(
        kw in low
        for kw in (
            "daily user sending quota exceeded",
            "sending limit",
            "rate limit",
            "too many messages",
            "quota exceeded",
        )
    )


def send_gmail_smtp(
    *,
    sender_email: str | None = None,
    recipient_email: str,
    subject: str,
    body: str,
    bcc_emails: list[str] | None = None,
    in_reply_to: str | None = None,
    references: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    smtp_client_factory: Any = None,
) -> dict[str, Any]:
    """Send an email via Gmail SMTP with BCC recipients in the SMTP envelope only (hidden from To/headers)."""
    smtp_email, smtp_password, smtp_host, smtp_port = get_smtp_config()
    effective_from = (sender_email or smtp_email).strip()
    clean_to = (recipient_email or "").strip()
    if not _VALID_EMAIL_RE.match(clean_to):
        raise ValueError("Invalid recipient email address.")

    clean_bcc: list[str] = []
    seen_bcc: set[str] = set()
    for addr in bcc_emails or []:
        s = (addr or "").strip()
        if s and _VALID_EMAIL_RE.match(s) and s.lower() != clean_to.lower() and s.lower() not in seen_bcc:
            seen_bcc.add(s.lower())
            clean_bcc.append(s)

    msg = build_submission_email_message(
        sender_email=effective_from,
        recipient_email=clean_to,
        subject=subject,
        body=body,
        bcc_emails=clean_bcc,
        in_reply_to=in_reply_to,
        references=references,
        attachments=attachments,
        include_bcc_header=True,
    )
    envelope_recipients = [clean_to, *clean_bcc]
    message_id = str(msg["Message-ID"] or "").strip()

    context = ssl.create_default_context()
    try:
        if smtp_client_factory is not None:
            server = smtp_client_factory(smtp_host, smtp_port)
        elif smtp_port == 465:
            server = smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=30, context=context)
        else:
            server = smtplib.SMTP(smtp_host, smtp_port, timeout=30)

        with server:
            if smtp_port != 465 and hasattr(server, "starttls"):
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
            server.login(smtp_email, smtp_password)
            # smtplib.SMTP.send_message strips Bcc headers from the transmitted copy
            # while delivering to all envelope_recipients (To + BCC).
            refused = server.send_message(msg, from_addr=effective_from, to_addrs=envelope_recipients)
            if refused:
                raise GmailSMTPConnectionError(f"SMTP server refused recipients: {', '.join(refused.keys())}")
    except smtplib.SMTPAuthenticationError as exc:
        logger.error("Gmail SMTP authentication failed for %s", smtp_email)
        raise GmailAuthError("Gmail SMTP authentication failed. Verify SMTP_EMAIL and SMTP_APP_PASSWORD.") from exc
    except smtplib.SMTPResponseException as exc:
        err_text = exc.smtp_error.decode("utf-8", errors="replace") if isinstance(exc.smtp_error, bytes) else str(exc.smtp_error)
        if _is_sending_limit_error(int(exc.smtp_code or 0), err_text):
            logger.error("Gmail sending limit reached (%s) when sending to %s", exc.smtp_code, clean_to)
            raise GmailSendingLimitError(
                f"Gmail sending limit reached (SMTP {exc.smtp_code}). Stopping without retrying."
            ) from exc
        logger.error("Gmail SMTP error (%s) sending to %s: %s", exc.smtp_code, clean_to, err_text)
        raise GmailSMTPConnectionError(f"Gmail SMTP error ({exc.smtp_code}): {err_text}") from exc
    except (smtplib.SMTPException, OSError, TimeoutError) as exc:
        logger.error("Gmail SMTP connection error sending to %s: %s", clean_to, exc)
        raise GmailSMTPConnectionError(f"Unable to send via Gmail SMTP: {exc}") from exc

    logger.info("Sent email via Gmail SMTP to %s (BCC count=%d, message_id=%s)", clean_to, len(clean_bcc), message_id)
    return {
        "provider_message_id": message_id,
        "provider_thread_id": None,
        "delivery_method": "SMTP",
        "envelope_recipients": envelope_recipients,
    }


def send_gmail_message(
    *,
    access_token: str,
    sender_email: str,
    recipient_email: str,
    subject: str,
    body: str,
    bcc_emails: list[str] | None = None,
    thread_id: str | None = None,
    in_reply_to: str | None = None,
    references: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    msg = build_submission_email_message(
        sender_email=sender_email,
        recipient_email=recipient_email,
        subject=subject,
        body=body,
        bcc_emails=bcc_emails,
        in_reply_to=in_reply_to,
        references=references,
        attachments=attachments,
        include_bcc_header=True,
    )

    raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
    payload: dict[str, Any] = {"raw": raw_b64}
    if thread_id:
        payload["threadId"] = thread_id

    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            GMAIL_SEND_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return {
            "provider_message_id": data.get("id"),
            "provider_thread_id": data.get("threadId"),
        }


def fetch_thread_messages(*, access_token: str, thread_id: str) -> list[dict[str, Any]]:
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(
            GMAIL_THREAD_URL.format(thread_id=thread_id),
            headers={"Authorization": f"Bearer {access_token}"},
            params={"format": "full"},
        )
        resp.raise_for_status()
        return resp.json().get("messages", [])


def _extract_plain_text_from_payload(payload: dict[str, Any] | None) -> str:
    if not payload:
        return ""
    mime = str(payload.get("mimeType") or "").lower()
    body = payload.get("body") or {}
    data = body.get("data")
    if data and mime == "text/plain":
        try:
            padded = data + "=" * (-len(data) % 4)
            return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace").strip()
        except Exception:
            pass
    for part in payload.get("parts") or []:
        text = _extract_plain_text_from_payload(part)
        if text:
            return text
    if data and mime.startswith("text/"):
        try:
            padded = data + "=" * (-len(data) % 4)
            decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace").strip()
            if mime == "text/html":
                decoded = re.sub(r"<[^>]+>", " ", decoded)
                decoded = re.sub(r"\s+", " ", decoded).strip()
            return decoded
        except Exception:
            pass
    return ""


def parse_gmail_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized sender, subject, date, and text snippet from a Gmail API message."""
    payload = msg.get("payload") or {}
    headers_raw = payload.get("headers") or []
    headers: dict[str, str] = {}
    for h in headers_raw:
        name = str(h.get("name") or "").strip().lower()
        if name:
            headers[name] = str(h.get("value") or "").strip()

    from_name, from_email = parseaddr(headers.get("from", ""))
    text = _extract_plain_text_from_payload(payload) or str(msg.get("snippet") or "").strip()
    return {
        "provider_message_id": str(msg.get("id") or "").strip(),
        "provider_thread_id": str(msg.get("threadId") or "").strip(),
        "from_name": from_name.strip(),
        "from_email": from_email.strip().lower(),
        "subject": headers.get("subject", ""),
        "date": headers.get("date", ""),
        "snippet": str(msg.get("snippet") or text[:500]).strip(),
        "body_text": text,
    }
