"""
Abacus Digital Chatbot - Transactional Email (PRD Phase 2 / 9.1)

Free-tier providers (Resend or Brevo). Follow-up emails are drafted by the bot but
queued for human approval by default; nothing reaches a visitor until someone on the
team approves it from the dashboard.

Internal notifications — lead alerts and client escalations — bypass approval and
go straight out, since they're for the team, not the visitor.

The lead notification is deliberately formatted as a mini sales brief: contact
block, what the visitor told us, qualification score with banding, and a next
step. Everything is scannable in a phone notification preview.
"""

import html
import logging
import re
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple

import httpx

from .config import settings
from .database import db
from .models import EmailRecord, EmailStatus, ProjectBrief

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}$")


def is_valid_email(address: str) -> bool:
    return bool(address and EMAIL_RE.match(address.strip()))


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

    async def _send_resend(self, record: EmailRecord) -> str:
        resp = await self._client.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {settings.resend_api_key}"},
            json={
                "from": settings.email_from,
                "to": [record.to_email],
                "reply_to": settings.email_reply_to,
                "subject": record.subject,
                "html": self._to_html(record.body),
                "text": record.body,
            },
        )
        resp.raise_for_status()
        return resp.json().get("id", "")

    async def _send_brevo(self, record: EmailRecord) -> str:
        name, address = self._parse_from(settings.email_from)
        resp = await self._client.post(
            "https://api.brevo.com/v3/smtp/email",
            headers={"api-key": settings.brevo_api_key, "accept": "application/json"},
            json={
                "sender": {"name": name, "email": address},
                "replyTo": {"email": settings.email_reply_to},
                "to": [{"email": record.to_email}],
                "subject": record.subject,
                "htmlContent": self._to_html(record.body),
                "textContent": record.body,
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

    @staticmethod
    def _to_html(body: str) -> str:
        """Minimal, safe text-to-HTML. Visitor-supplied content is escaped.

        Renders the plain-text body with:
        - section headers under a line of box-drawing characters,
        - bold spans for **text**,
        - clickable URLs,
        - and monospace sections for the aligned key/value blocks so they
          stay readable when the columns are wider than the mobile viewport.
        """
        escaped = html.escape(body)

        # Bold.
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)

        # URLs become clickable.
        escaped = re.sub(
            r"(https?://[^\s<]+)",
            r'<a href="\1" style="color:#0a66c2;text-decoration:none">\1</a>',
            escaped,
        )

        # Section headers of the form:
        # ─────  CONTACT  ─────
        # The five box-drawing characters on each side are converted into a
        # small caps heading.
        def _section_header(match: re.Match) -> str:
            label = match.group(1).strip()
            return (
                '<p style="margin:20px 0 6px;font-size:11px;font-weight:600;'
                'letter-spacing:0.08em;color:#6b7280;text-transform:uppercase">'
                f'{label}</p>'
            )

        escaped = re.sub(
            r"─{3,}\s+(.+?)\s+─{3,}",
            _section_header,
            escaped,
        )

        # Preserve the alignment of the key/value blocks by rendering runs of
        # indented lines inside a <pre> block with a monospace font.
        def _preserve_block(match: re.Match) -> str:
            block = match.group(0)
            return (
                '<pre style="margin:4px 0 12px;font-family:ui-monospace,'
                'SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;'
                'line-height:1.55;white-space:pre-wrap;word-break:break-word">'
                f'{block}</pre>'
            )

        escaped = re.sub(
            r"(?:^[ \t]{2,}\S.*(?:\n|$))+",
            _preserve_block,
            escaped,
            flags=re.MULTILINE,
        )

        # Everything else: newlines become <br>.
        escaped = escaped.replace("\n", "<br>")

        return (
            '<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;'
            'font-size:15px;line-height:1.6;color:#1a1a1a;max-width:640px">'
            f"{escaped}"
            '<hr style="border:none;border-top:1px solid #e5e5e5;margin:24px 0">'
            '<p style="font-size:12px;color:#888">Abacus Digital · '
            '<a href="https://www.abacusdigital.net" style="color:#888">'
            'abacusdigital.net</a></p>'
            "</div>"
        )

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
        """Phase 3 login link. Sent immediately — approval would defeat the purpose."""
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
        known — a snapshot of whatever's been gathered so far. Not a
        customer-facing message, so it bypasses approval.

        The body is a mini sales brief: contact block, what they told us,
        qualification with score band, next step. Empty rows are hidden so a
        visitor who only gave two facts produces a two-line email, not a
        wall of dashes.
        """
        def _clean(value: Any) -> str:
            if value in (None, "", "null", []):
                return ""
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            return str(value).replace("_", " ").strip()

        def _display(value: Any) -> str:
            return _clean(value) or "—"

        # Qualification score banding — a glance at the inbox shows how hot
        # the lead is without opening the message.
        try:
            score = float(lead_data.get("qualification_score") or 0)
        except (TypeError, ValueError):
            score = 0.0

        if score <= 1.0:
            score = score * 100
            
        if score >= 80:
            score_band = "STRONG"
        elif score >= 60:
            score_band = "QUALIFIED"
        elif score >= 40:
            score_band = "WARM"
        else:
            score_band = "EARLY"

        # Contact block. Only rows with content are rendered.
        contact_pairs: List[Tuple[str, str]] = []
        for label, key in (
            ("Name", "name"),
            ("Email", "email"),
            ("Phone", "phone"),
            ("Company", "company"),
            ("Business", "business_type"),
        ):
            value = _clean(lead_data.get(key))
            if value or label in ("Name", "Email"):
                contact_pairs.append((label, value or "Not provided"))
        contact_block = (
            "\n".join(f"  {label:<9} {value}" for label, value in contact_pairs)
            or "  (no contact details captured)"
        )

        # Discovery block.
        discovery_pairs: List[Tuple[str, str]] = []
        for label, key in (
            ("Goal", "goals"),
            ("Current state", "current_state"),
            ("Pain point", "pain_point"),
            ("Constraints", "constraints"),
            ("Budget band", "budget_band"),
            ("Timeline", "timeline"),
            ("Success criteria", "success_criteria"),
        ):
            value = _clean(lead_data.get(key))
            if value:
                discovery_pairs.append((label, value))
        discovery_block = (
            "\n".join(f"  {label:<15} {value}" for label, value in discovery_pairs)
            or "  (no discovery details captured)"
        )

        # Qualification block. Score always shows; the other rows are hidden
        # when empty.
        # Build the score breakdown — Devangi asked for detail on WHY each lead scored what it did.
        _bd_budget_raw = str(lead_data.get("budget_band") or "").strip()
        _bd_timeline_raw = str(lead_data.get("timeline") or "").strip()
        _bd_dm_raw = str(lead_data.get("decision_maker") or "").strip()
        _bd_budget_pts = _bd_budget_raw if _bd_budget_raw else "(not stated)"
        _bd_timeline_pts = _bd_timeline_raw if _bd_timeline_raw else "(not stated)"
        _bd_dm_pts = _bd_dm_raw if _bd_dm_raw else "(not stated)"
        score_breakdown = (
            f"Budget: {_bd_budget_pts}  |  "
            f"Timeline: {_bd_timeline_pts}  |  "
            f"Decision-maker: {_bd_dm_pts}"
        )
        qualification_pairs: List[Tuple[str, str]] = [
            ("Score", f"{score:.0f} / 100  ({score_band})"),
            ("Signals", score_breakdown),
        ]
        for label, key in (
            ("Interested in", "service_interest"),
            ("Decision maker", "decision_maker"),
        ):
            value = _clean(lead_data.get(key))
            qualification_pairs.append((label, value or "Not provided"))

        session_url = f"https://abacus-chatbot-rito.vercel.app/admin/sessions/{session_id}"
        qualification_pairs.append(("Session", session_url))

        qualification_block = "\n".join(
            f"  {label:<15} {value}"
            for label, value in qualification_pairs
        )

        # Optional transcript excerpt. The orchestrator can attach a
        # `transcript_excerpt` key to `lead_data`; if present it renders below
        # the next-step block, otherwise this section is skipped silently.
        transcript_excerpt = _clean(lead_data.get("transcript_excerpt"))
        transcript_section = ""
        if transcript_excerpt:
            transcript_section = (
                "\n"
                "─────  RECENT TRANSCRIPT  ─────\n"
                f"{transcript_excerpt}\n"
            )

        visitor_name = _display(lead_data.get("name"))
        visitor_company = _clean(lead_data.get("company"))

        body = f"""A qualified prospect just finished a discovery chat on the site.

─────  CONTACT  ─────
{contact_block}

─────  WHAT THEY TOLD US  ─────
{discovery_block}

─────  QUALIFICATION  ─────
{qualification_block}

─────  NEXT STEP  ─────
Reply directly to this email to reach {visitor_name}.
{transcript_section}"""

        company_suffix = f" — {visitor_company}" if visitor_company else ""
        subject = f"New lead: {visitor_name}{company_suffix}  ·  {score_band}"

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
        session_url = f"https://abacus-chatbot-rito.vercel.app/admin/sessions/{session_id}"
        body = f"""A client conversation has been escalated from the support chat.

─────  CLIENT  ─────
  Name      {client_name}
  Company   {client_company or '—'}

─────  REASON  ─────
{reason}

─────  CONVERSATION SUMMARY  ─────
{transcript_summary}

─────  NEXT STEP  ─────
Follow up with the client directly.
  Session   {session_url}"""

        return await self.queue(
            to_email=manager_email,
            subject=f"[Escalation] {client_company or client_name} needs a human",
            body=body,
            session_id=session_id,
            force_send=True,
        )


email_service = EmailService()