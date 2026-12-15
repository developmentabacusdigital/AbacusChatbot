"""
Abacus Digital Chatbot - Transactional Email (PRD Phase 2 / 9.1)

Free-tier providers (Resend or Brevo). Follow-up emails are drafted by the bot but
queued for human approval by default; nothing reaches a visitor until someone on the
team approves it from the dashboard.

Internal notifications (lead alerts and client escalations) bypass approval and go
straight out, since they're for the team, not the visitor.

The lead notification is a one-screen intake form: contact block, what the visitor
told us, qualification with score banding, and a next step. EVERY field is always
rendered; anything the visitor did not give us reads "(Not provided)" so the team
can see at a glance what is still unknown.
"""

import html
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx

from .config import settings
from .database import db
from .models import EmailRecord, EmailStatus, ProjectBrief

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}$")

# The admin dashboard lives on the backend deployment, NOT on the Framer
# frontend. The base URL is configurable via settings.admin_session_url_base;
# the constant remains the production default and a fallback for tests.
ADMIN_SESSION_URL_BASE = "https://abacus-chatbot-rito.vercel.app/admin/sessions"

def _admin_session_url_base() -> str:
    base = getattr(settings, "admin_session_url_base", "") or ADMIN_SESSION_URL_BASE
    base = str(base or "").strip()
    if not base:
        base = ADMIN_SESSION_URL_BASE
    return base.rstrip("/")

NOT_PROVIDED = "(Not provided)"
_LABEL_WIDTH = 18  # widest label is "Success criteria" (16) -> always 2+ spaces of padding

_SECTION_RULE = "─────"


def is_valid_email(address: str) -> bool:
    return bool(address and EMAIL_RE.match(address.strip()))


def admin_session_url(session_id: Optional[str]) -> str:
    """Absolute admin link for a session; never renders the string 'None'."""
    sid = str(session_id).strip() if session_id is not None else ""
    if not sid or sid.lower() == "none":
        return NOT_PROVIDED
    return f"{_admin_session_url_base()}/{sid}"


class EmailService:
    """Drafts, queues, and sends transactional email."""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None

    async def initialize(self):
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(20.0))

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    @property
    def configured(self) -> bool:
        if settings.email_provider == "resend":
            return bool(settings.resend_api_key)
        if settings.email_provider == "brevo":
            return bool(settings.brevo_api_key)
        return False

    # ------------------------------------------------------------------
    # Queue / send
    # ------------------------------------------------------------------

    async def queue(
        self,
        to_email: str,
        subject: str,
        body: str,
        session_id: Optional[str] = None,
        force_send: bool = False,
    ) -> EmailRecord:
        """
        Persist an email. Sends immediately only when approval is not required
        (or the caller explicitly overrides, e.g. a magic link or an internal
        team notification).
        """
        record = EmailRecord(
            session_id=session_id,
            to_email=to_email.strip(),
            subject=subject,
            body=body,
            status=EmailStatus.PENDING_APPROVAL,
        )

        if not is_valid_email(record.to_email):
            record.status = EmailStatus.FAILED
            record.error = "invalid recipient address"
            await db.save_email(record)
            return record

        should_send = force_send or not settings.email_require_approval
        if should_send:
            record.status = EmailStatus.APPROVED

        await db.save_email(record)

        if should_send:
            await self.send(record)

        return record

    async def approve_and_send(
        self, email_id: str, edited_body: Optional[str] = None
    ) -> Optional[EmailRecord]:
        """Human approval path from the dashboard."""
        record = await db.get_email(email_id)
        if not record or record.status not in (EmailStatus.PENDING_APPROVAL, EmailStatus.FAILED):
            return record
        if edited_body:
            record.body = edited_body
        record.status = EmailStatus.APPROVED
        await db.save_email(record)
        return await self.send(record)

    async def reject(self, email_id: str) -> Optional[EmailRecord]:
        record = await db.get_email(email_id)
        if not record:
            return None
        record.status = EmailStatus.REJECTED
        await db.save_email(record)
        return record

    async def send(self, record: EmailRecord) -> EmailRecord:
        """Deliver an approved email through the configured provider."""
        if not self.configured:
            record.status = EmailStatus.FAILED
            record.error = f"email provider '{settings.email_provider}' is not configured"
            logger.warning(f"Email {record.id} not sent: {record.error}")
            await db.save_email(record)
            return record

        await self.initialize()

        try:
            if settings.email_provider == "resend":
                message_id = await self._send_resend(record)
            else:
                message_id = await self._send_brevo(record)

            record.status = EmailStatus.SENT
            record.provider_message_id = message_id
            record.sent_at = datetime.utcnow().isoformat()
            record.error = None
            logger.info(f"Email {record.id} sent to {record.to_email}")
        except Exception as e:
            record.status = EmailStatus.FAILED
            record.error = str(e)[:500]
            logger.error(f"Email {record.id} failed: {e}")

        await db.save_email(record)
        return record

    @staticmethod
    def _split_body(body: str) -> Tuple[str, str]:
        marker = "\n\n<!--HTML-->\n"
        if marker in (body or ""):
            text, html_body = body.split(marker, 1)
            return text, html_body
        return body or "", EmailService._to_html(body or "")

    async def _send_resend(self, record: EmailRecord) -> str:
        text_body, html_body = self._split_body(record.body)
        resp = await self._client.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {settings.resend_api_key}"},
            json={
                "from": settings.email_from,
                "to": [record.to_email],
                "reply_to": settings.email_reply_to,
                "subject": record.subject,
                "html": html_body,
                "text": text_body,
            },
        )
        resp.raise_for_status()
        return resp.json().get("id", "")

    async def _send_brevo(self, record: EmailRecord) -> str:
        text_body, html_body = self._split_body(record.body)
        name, address = self._parse_from(settings.email_from)
        resp = await self._client.post(
            "https://api.brevo.com/v3/smtp/email",
            headers={"api-key": settings.brevo_api_key, "accept": "application/json"},
            json={
                "sender": {"name": name, "email": address},
                "replyTo": {"email": settings.email_reply_to},
                "to": [{"email": record.to_email}],
                "subject": record.subject,
                "htmlContent": html_body,
                "textContent": text_body,
            },
        )
        resp.raise_for_status()
        return str(resp.json().get("messageId", ""))

    @staticmethod
    def _parse_from(from_header: str) -> Tuple[str, str]:
        match = re.match(r"^\s*(.*?)\s*<([^>]+)>\s*$", from_header)
        if match:
            return match.group(1) or "Abacus Digital", match.group(2)
        return "Abacus Digital", from_header.strip()

    # ------------------------------------------------------------------
    # Text -> HTML
    # ------------------------------------------------------------------

    # A form row is "  Label<2+ spaces>Value". Labels only ever contain single spaces.
    _FORM_ROW_RE = re.compile(r"^[ \t]{2,}(\S.*?)[ \t]{2,}(\S.*)$")
    _FORM_BLOCK_RE = re.compile(r"(?:^[ \t]{2,}\S.*(?:\n|$))+", re.MULTILINE)
    _SECTION_HEADER_RE = re.compile(r"\n*─{3,}[ \t]+(.+?)[ \t]+─{3,}[ \t]*\n?")

    @classmethod
    def _render_form_block(cls, block: str) -> str:
        """Render an aligned key/value block as a table (or monospace if it isn't one)."""
        lines = [ln for ln in block.split("\n") if ln.strip()]
        parsed = [cls._FORM_ROW_RE.match(ln) for ln in lines]

        if lines and all(parsed):
            rows = []
            for match in parsed:
                label, value = match.group(1).strip(), match.group(2).strip()
                if value == html.escape(NOT_PROVIDED):
                    value_html = (
                        '<span style="color:#9ca3af;font-style:italic">'
                        f"{value}</span>"
                    )
                elif EMAIL_RE.match(value):
                    value_html = (
                        f'<a href="mailto:{value}" style="color:#0a66c2;'
                        f'text-decoration:none">{value}</a>'
                    )
                else:
                    value_html = value
                rows.append(
                    "<tr>"
                    '<td style="padding:7px 16px 7px 0;width:150px;vertical-align:top;'
                    'font-size:13px;color:#6b7280;border-bottom:1px solid #f0f0f0">'
                    f"{label}</td>"
                    '<td style="padding:7px 0;vertical-align:top;font-size:14px;'
                    'color:#111827;border-bottom:1px solid #f0f0f0;word-break:break-word">'
                    f"{value_html}</td>"
                    "</tr>"
                )
            return (
                '<table role="presentation" cellpadding="0" cellspacing="0" '
                'style="width:100%;border-collapse:collapse;margin:0 0 6px">'
                + "".join(rows)
                + "</table>"
            )

        return (
            '<pre style="margin:4px 0 12px;font-family:ui-monospace,SFMono-Regular,'
            "Menlo,Consolas,monospace;font-size:13px;line-height:1.55;"
            'white-space:pre-wrap;word-break:break-word">'
            f"{block.rstrip()}</pre>"
        )

    @classmethod
    def _to_html(cls, body: str) -> str:
        """Minimal, safe text-to-HTML. Visitor-supplied content is escaped first.

        Renders the plain-text body with:
        - section headers (a box-drawing rule around a label) as small-caps headings,
        - aligned key/value blocks as a two-column table,
        - bold spans for **text**,
        - clickable URLs.
        """
        escaped = html.escape(body)

        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)

        escaped = re.sub(
            r"(https?://[^\s<]+)",
            r'<a href="\1" style="color:#0a66c2;text-decoration:none">\1</a>',
            escaped,
        )

        def _section_header(match: re.Match) -> str:
            label = match.group(1).strip()
            return (
                '<p style="margin:22px 0 6px;padding-bottom:4px;font-size:11px;'
                "font-weight:600;letter-spacing:0.08em;color:#6b7280;"
                'text-transform:uppercase;border-bottom:2px solid #e5e5e5">'
                f"{label}</p>"
            )

        escaped = cls._SECTION_HEADER_RE.sub(_section_header, escaped)
        escaped = cls._FORM_BLOCK_RE.sub(lambda m: cls._render_form_block(m.group(0)), escaped)

        escaped = escaped.replace("\n", "<br>")
        # Block elements already carry their own spacing; drop stray <br> around them.
        escaped = re.sub(r"(?:<br>)+(?=<(?:table|pre|p)\b)", "", escaped)
        escaped = re.sub(r"(</(?:table|pre|p)>)(?:<br>)+", r"\1", escaped)

        return (
            '<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;'
            'font-size:15px;line-height:1.6;color:#1a1a1a;max-width:640px">'
            f"{escaped}"
            '<hr style="border:none;border-top:1px solid #e5e5e5;margin:24px 0">'
            '<p style="font-size:12px;color:#888">Abacus Digital · '
            '<a href="https://www.abacusdigital.net" style="color:#888">'
            "abacusdigital.net</a></p>"
            "</div>"
        )

    # ------------------------------------------------------------------
    # Form helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean(value: Any, humanize: bool = False) -> str:
        """Normalise a lead value to single-line text; '' when there is nothing."""
        if value is None:
            return ""
        if isinstance(value, bool):
            return "Yes" if value else "No"
        if isinstance(value, (list, tuple, set)):
            value = ", ".join(str(v).strip() for v in value if v not in (None, ""))
        text = " ".join(str(value).split())  # collapse newlines / runs of spaces
        if text.lower() in ("null", "none", "[]", "{}"):
            return ""
        # Only enum-style fields (budget_band, timeline) get underscores removed;
        # emails and URLs must keep theirs.
        return text.replace("_", " ") if humanize else text

    @staticmethod
    def _form_rows(rows: List[Tuple[str, str]]) -> str:
        """Aligned 'Label   Value' lines. Empty values always read (Not provided)."""
        return "\n".join(
            f"  {label:<{_LABEL_WIDTH}}{value or NOT_PROVIDED}" for label, value in rows
        )

    @staticmethod
    def _score_band(score: float) -> str:
        if score >= 80:
            return "STRONG"
        if score >= 60:
            return "QUALIFIED"
        if score >= 40:
            return "WARM"
        return "EARLY"

    # ------------------------------------------------------------------
    # Visitor-facing drafting
    # ------------------------------------------------------------------

    async def draft_intake_followup(
        self,
        to_email: str,
        brief: ProjectBrief,
        session_id: str,
        visitor_name: Optional[str] = None,
    ) -> EmailRecord:
        """Draft the post-discovery summary email for the visitor (PRD 7.6)."""
        greeting = f"Hi {visitor_name}," if visitor_name else "Hi,"
        services = ", ".join(brief.recommended_services) or "the right mix of our services"

        body = f"""{greeting}

Thanks for taking the time to walk me through your project. Here's the summary I've passed to the Abacus Digital team so you can check I've got it right.

{brief.summary}

WHAT YOU'RE TRYING TO ACHIEVE
{chr(10).join('• ' + g for g in brief.goals) or '• (to confirm on the call)'}

WHERE THINGS STAND TODAY
{brief.current_state}

BUDGET AND TIMING
Budget band: {(brief.budget_band or 'to be confirmed').replace('_', ' ')}
Timeline: {(brief.timeline or 'to be confirmed').replace('_', ' ')}

WHAT WE'D SUGGEST
{services}
{brief.bundle_rationale}

If anything above is wrong or incomplete, just reply to this email and we'll correct it before the call.

You can book a time here: {settings.calendly_url}

Speak soon,
The Abacus Digital team"""

        return await self.queue(
            to_email=to_email,
            subject=f"Your project summary — {brief.title or 'Abacus Digital'}",
            body=body,
            session_id=session_id,
        )

    async def draft_booking_confirmation(
        self, to_email: str, session_id: str, visitor_name: Optional[str] = None
    ) -> EmailRecord:
        """Confirm booking details by email (PRD 7.3)."""
        greeting = f"Hi {visitor_name}," if visitor_name else "Hi,"
        body = f"""{greeting}

Thanks for chatting with us. Here's your link to book a free discovery call with the Abacus Digital team:

{settings.calendly_url}

The call runs about 30 minutes. We'll dig into your requirements, talk through the approach we'd take, and give you a clear picture of scope and next steps. No obligation either way.

If none of the times work, reply to this email and we'll find something that does.

The Abacus Digital team"""

        return await self.queue(
            to_email=to_email,
            subject="Book your discovery call with Abacus Digital",
            body=body,
            session_id=session_id,
        )

    async def send_magic_link(self, to_email: str, token: str) -> EmailRecord:
        """Phase 3 login link. Sent immediately; approval would defeat the purpose."""
        link = f"{settings.client_portal_url}?token={token}"
        body = f"""Hi,

Here's your secure sign-in link for the Abacus Digital client portal:

{link}

The link works once and expires in {settings.magic_link_ttl_minutes} minutes. If you didn't request it, you can ignore this email — no one can sign in without it.

The Abacus Digital team"""

        return await self.queue(
            to_email=to_email,
            subject="Your Abacus Digital sign-in link",
            body=body,
            force_send=True,
        )

    # ------------------------------------------------------------------
    # Internal team notifications (bypass approval)
    # ------------------------------------------------------------------

    async def notify_new_lead(
        self,
        to_email: str,
        lead_data: Dict[str, Any],
        session_id: str,
    ) -> EmailRecord:
        """
        Internal alert fired the moment a visitor's name and email are both
        known: a snapshot of whatever has been gathered so far. Not a
        customer-facing message, so it bypasses approval.

        The body is an intake form. Every row is ALWAYS present; a field the
        visitor never gave us reads "(Not provided)" so an early drop-off
        looks like a complete-but-sparse record, not a half-finished email.
        """
        clean = self._clean

        # --- Qualification score + band -------------------------------------
        try:
            score = float(lead_data.get("qualification_score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        if 0 < score <= 1.0:  # scorer may return 0-1; the form always shows 0-100
            score *= 100
        score = max(0.0, min(score, 100.0))
        score_band = self._score_band(score)

        # --- Contact --------------------------------------------------------
        contact_block = self._form_rows([
            ("Name", clean(lead_data.get("name"))),
            ("Email", clean(lead_data.get("email"))),
            ("Phone", clean(lead_data.get("phone"))),
            ("Company", clean(lead_data.get("company"))),
            ("Business type", clean(lead_data.get("business_type"))),
        ])

        # --- Discovery ------------------------------------------------------
        discovery_block = self._form_rows([
            ("Goal", clean(lead_data.get("goals"))),
            ("Current state", clean(lead_data.get("current_state"))),
            ("Current site", clean(lead_data.get("current_site_url"))),
            ("Pain point", clean(lead_data.get("pain_point"))),
            ("Constraints", clean(lead_data.get("constraints"))),
            ("Budget band", clean(lead_data.get("budget_band"), humanize=True)),
            ("Timeline", clean(lead_data.get("timeline"), humanize=True)),
            ("Success criteria", clean(lead_data.get("success_criteria"))),
        ])

        # --- Qualification --------------------------------------------------
        # Which of the four signals the team cares most about we actually have.
        signals = (
            ("Budget", clean(lead_data.get("budget_band"))),
            ("Timeline", clean(lead_data.get("timeline"))),
            ("Decision maker", clean(lead_data.get("decision_maker"))),
            ("Pain point", clean(lead_data.get("pain_point"))),
        )
        captured = [name for name, value in signals if value]
        signals_text = f"{len(captured)} of {len(signals)}"
        if captured:
            signals_text += f"  ({', '.join(captured)})"

        qualification_block = self._form_rows([
            ("Score", f"{score:.0f} / 100  ({score_band})"),
            ("Signals captured", signals_text),
            ("Interested in", clean(lead_data.get("service_interest"))),
            ("Decision maker", clean(lead_data.get("decision_maker"))),
            ("Session", admin_session_url(session_id)),
        ])

        # --- Next step ------------------------------------------------------
        visitor_name = clean(lead_data.get("name"))
        visitor_email = clean(lead_data.get("email"))
        visitor_company = clean(lead_data.get("company"))

        if is_valid_email(visitor_email):
            who = visitor_name or "the visitor"
            next_step = f"Reach out to {who} at {visitor_email}."
        else:
            next_step = "Follow up once an email address has been captured."

        # Optional transcript excerpt attached by the orchestrator.
        transcript_excerpt = clean(lead_data.get("transcript_excerpt"))
        transcript_section = (
            f"\n\n{_SECTION_RULE}  RECENT TRANSCRIPT  {_SECTION_RULE}\n{transcript_excerpt}"
            if transcript_excerpt
            else ""
        )

        body = (
            "A new lead has just come in through the website chat.\n"
            "\n"
            f"{_SECTION_RULE}  CONTACT  {_SECTION_RULE}\n"
            f"{contact_block}\n"
            "\n"
            f"{_SECTION_RULE}  WHAT THEY TOLD US  {_SECTION_RULE}\n"
            f"{discovery_block}\n"
            "\n"
            f"{_SECTION_RULE}  QUALIFICATION  {_SECTION_RULE}\n"
            f"{qualification_block}\n"
            "\n"
            f"{_SECTION_RULE}  NEXT STEP  {_SECTION_RULE}\n"
            f"{next_step}"
            f"{transcript_section}"
        )

        company_suffix = f" — {visitor_company}" if visitor_company else ""
        subject = f"New lead: {visitor_name or 'Unnamed visitor'}{company_suffix}  ·  {score_band}"

        return await self.queue(
            to_email=to_email,
            subject=subject,
            body=body,
            session_id=session_id,
            force_send=True,
        )

    async def notify_escalation(
        self,
        manager_email: str,
        client_name: str,
        client_company: str,
        reason: str,
        transcript_summary: str,
        session_id: str,
    ) -> EmailRecord:
        """Alert the account manager that a client conversation needs a human (PRD 7.7)."""
        client_rows = self._form_rows([
            ("Name", self._clean(client_name)),
            ("Company", self._clean(client_company)),
        ])
        body = (
            "A client conversation has been escalated from the support chat.\n"
            "\n"
            f"{_SECTION_RULE}  CLIENT  {_SECTION_RULE}\n"
            f"{client_rows}\n"
            "\n"
            f"{_SECTION_RULE}  REASON  {_SECTION_RULE}\n"
            f"{reason}\n"
            "\n"
            f"{_SECTION_RULE}  CONVERSATION SUMMARY  {_SECTION_RULE}\n"
            f"{transcript_summary}\n"
            "\n"
            f"{_SECTION_RULE}  NEXT STEP  {_SECTION_RULE}\n"
            "Follow up with the client directly.\n"
            f"{self._form_rows([('Session', admin_session_url(session_id))])}"
        )

        return await self.queue(
            to_email=manager_email,
            subject=f"[Escalation] {client_company or client_name} needs a human",
            body=body,
            session_id=session_id,
            force_send=True,
        )


email_service = EmailService()