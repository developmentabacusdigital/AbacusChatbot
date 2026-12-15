import asyncio
import html
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from .config import settings
from .database import db
from .email_service import email_service, is_valid_email, admin_session_url
from .lead_qualifier import QUALIFICATION_THRESHOLD

logger = logging.getLogger(__name__)

TEAM_INBOX = "development.abacusdigital@gmail.com"
EVENT_ESCALATION = "escalation"
EVENT_COMPLETED_QUALIFIED = "completed_qualified"
EVENT_ABANDONED_LEAD = "abandoned_lead"
MAX_ATTEMPTS = 6
BASE_RETRY_SECONDS = 60
MAX_RETRY_SECONDS = 3600
STALE_PROCESSING_SECONDS = 900


def _now() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _parse_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return None


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple, set)):
        value = ", ".join(str(v).strip() for v in value if v not in (None, ""))
    text = " ".join(str(value).split())
    if text.lower() in {"", "none", "null", "[]", "{}"}:
        return ""
    return text


def _score(value: Any) -> float:
    try:
        score = float(value or 0)
    except (TypeError, ValueError):
        score = 0.0
    if 0 < score <= 1.0:
        score *= 100
    return max(0.0, min(score, 100.0))


_GENERIC_REQUIREMENT_VALUES = {
    "", "general", "other", "n/a", "na", "none", "unknown", "hi", "hello", "hey",
    "greetings", "test", "testing", "help", "info", "information",
}


def _has_genuine_requirement(lead: Optional[Dict[str, Any]], brief: Optional[Dict[str, Any]] = None) -> bool:
    """True only when persisted lead/brief contains an identifiable business requirement.

    Uses actual persisted fields:
    - LeadRecord.pain_point (primary requirement field)
    - LeadRecord.service_interest is NOT sufficient by itself (generic labels like SEO/web design)
    - BriefRecord.goals/current_state/summary/title may contain project description context
    Greetings/empty/generic values do not qualify.
    """
    lead = lead or {}
    brief = brief or {}

    pain_point = _clean(lead.get("pain_point"))
    if len(pain_point) >= 8 and pain_point.lower() not in _GENERIC_REQUIREMENT_VALUES:
        return True

    for key in ("goals", "current_state"):
        value = brief.get(key)
        if isinstance(value, list):
            value = " ".join(str(v) for v in value)
        text = _clean(value)
        if len(text) >= 12 and text.lower() not in _GENERIC_REQUIREMENT_VALUES:
            return True

    for key in ("summary", "title"):
        value = brief.get(key)
        if isinstance(value, list):
            value = " ".join(str(v) for v in value)
        text = _clean(value)
        # summary/title can be generic; require a bit more substance
        if len(text) >= 20 and text.lower() not in _GENERIC_REQUIREMENT_VALUES:
            return True

    # Generic service-interest labels/business type/company are intentionally ignored.
    return False


def _is_qualified(score: float) -> bool:
    # threshold is stored as 0-1 in app logic
    return score >= (QUALIFICATION_THRESHOLD * 100)


def team_recipients() -> List[str]:
    recipients = [TEAM_INBOX]
    configured = getattr(settings, "lead_notification_email", "") or ""
    for item in configured.split(","):
        email = item.strip()
        if is_valid_email(email) and email.lower() not in {r.lower() for r in recipients}:
            recipients.append(email)
    return recipients


def _next_retry(attempt_count: int) -> Optional[str]:
    if attempt_count >= MAX_ATTEMPTS:
        return None
    delay = min(MAX_RETRY_SECONDS, BASE_RETRY_SECONDS * (2 ** max(0, attempt_count - 1)))
    return (datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=delay)).isoformat()

class NotificationService:
    def _eligible_for_completed_qualified(self, lead: Dict[str, Any], score: float) -> bool:
        return _is_qualified(score)

    def _eligible_for_abandoned(self, lead: Dict[str, Any], score: float, brief: Optional[Dict[str, Any]] = None) -> tuple[bool, str]:
        if _is_qualified(score):
            return True, "Abandoned conversation met qualification threshold"
        email = _clean(lead.get("email"))
        if is_valid_email(email) and _has_genuine_requirement(lead, brief):
            return True, "Abandoned conversation included valid email and genuine business requirement"
        return False, ""

    async def notify_escalation(self, session_id: str, *, reason: str = "", escalation_id: Optional[str] = None, source: str = "public") -> None:
        recipients = team_recipients()
        for recipient in recipients:
            await self._enqueue_and_process(
                session_id=session_id,
                event_type=EVENT_ESCALATION,
                recipient=recipient,
                reason=reason or "Conversation escalated to human support",
                extra={"escalation_id": escalation_id, "source": source},
            )

    async def notify_completed_or_abandoned(self, session_id: str, *, final_status: str) -> None:
        lead = await self._get_lead_dict(session_id)
        brief = await self._get_brief_dict(session_id)
        score = _score((lead or {}).get("qualification_score"))
        if final_status == "completed":
            if self._eligible_for_completed_qualified(lead or {}, score):
                for recipient in team_recipients():
                    await self._enqueue_and_process(
                        session_id=session_id,
                        event_type=EVENT_COMPLETED_QUALIFIED,
                        recipient=recipient,
                        reason="Completed conversation met qualification threshold",
                        extra={"final_status": final_status},
                    )
            return
        if final_status == "abandoned":
            eligible, reason = self._eligible_for_abandoned(lead or {}, score, brief)
            if eligible:
                for recipient in team_recipients():
                    await self._enqueue_and_process(
                        session_id=session_id,
                        event_type=EVENT_ABANDONED_LEAD,
                        recipient=recipient,
                        reason=reason,
                        extra={"final_status": final_status},
                    )

    async def process_pending(self, limit: int = 20) -> Dict[str, Any]:
        claimed = await db.claim_pending_notification_events(limit=limit, stale_processing_seconds=STALE_PROCESSING_SECONDS)
        results = {"claimed": len(claimed), "accepted": 0, "failed": 0, "skipped": 0}
        for event in claimed:
            outcome = await self._deliver_event(event)
            results[outcome] = results.get(outcome, 0) + 1
        return results

    async def _enqueue_and_process(self, *, session_id: str, event_type: str, recipient: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
        try:
            event = await db.create_notification_event(
                session_id=session_id,
                event_type=event_type,
                recipient_email=recipient,
                payload={"reason": reason, **(extra or {})},
            )
            if not event:
                return
            claimed = await db.claim_notification_event_by_id(event["id"], stale_processing_seconds=STALE_PROCESSING_SECONDS)
            if claimed:
                await self._deliver_event(claimed)
        except Exception:
            logger.exception("Notification enqueue/process failed for session=%s event=%s", session_id, event_type)

    @staticmethod
    def _is_permanent_error(err: str) -> bool:
        e = (err or "").lower()
        if "http 429" in e or "rate limit" in e:
            return False
        if "http 401" in e or "http 403" in e or "http 400" in e or "http 404" in e or "http 422" in e:
            return True
        if "invalid recipient" in e:
            return True
        return False

    async def _deliver_event(self, event: Dict[str, Any]) -> str:
        event_id = event["id"]
        session_id = event["session_id"]
        recipient = event["recipient_email"]
        event_type = event["event_type"]
        payload = event.get("payload") or {}
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                payload = {"reason": payload}
        reason = _clean(payload.get("reason")) or event_type
        context = await self._build_context(session_id)
        if not context.get("session"):
            await db.mark_notification_event_failed(
                event_id,
                "session not found",
                _next_retry(event.get("attempt_count", 1)),
                max_attempts=event.get("max_attempts", MAX_ATTEMPTS),
                attempt_count=event.get("attempt_count", 1),
            )
            return "failed"
        subject, body = self._render(event_type, reason, context, payload)
        try:
            from .models import EmailRecord, EmailStatus
            record = EmailRecord(
                session_id=session_id,
                to_email=recipient,
                subject=subject,
                body=body,
                status=EmailStatus.APPROVED,
            )
            if not is_valid_email(recipient):
                await db.mark_notification_event_failed(event_id, "invalid recipient", None)
                return "failed"
            if not email_service.configured:
                # retryable: config may be fixed before max attempts
                await db.mark_notification_event_failed(
                    event_id,
                    f"email provider '{settings.email_provider}' is not configured",
                    _next_retry(event.get("attempt_count", 1)),
                    max_attempts=event.get("max_attempts", MAX_ATTEMPTS),
                    attempt_count=event.get("attempt_count", 1),
                )
                return "failed"
            await email_service.initialize()
            if settings.email_provider == "resend":
                message_id = await email_service._send_resend(record)
            else:
                message_id = await email_service._send_brevo(record)
            # Provider HTTP success means provider accepted the message for delivery;
            # it does NOT prove inbox delivery. Persist acceptance state separately.
            await db.mark_notification_event_accepted(event_id, message_id or "")
            logger.info("Notification accepted by provider session=%s event=%s recipient=%s provider_id_present=%s", session_id, event_type, recipient, bool(message_id))
            return "accepted"
        except Exception as e:
            err = str(e)[:500]
            retry_at = None if self._is_permanent_error(err) else _next_retry(event.get("attempt_count", 1))
            await db.mark_notification_event_failed(
                event_id,
                err,
                retry_at,
                max_attempts=event.get("max_attempts", MAX_ATTEMPTS),
                attempt_count=event.get("attempt_count", 1),
            )
            logger.warning("Notification delivery failed session=%s event=%s recipient=%s err=%s", session_id, event_type, recipient, err)
            return "failed"

    async def _get_lead_dict(self, session_id: str) -> Optional[Dict[str, Any]]:
        lead = await db.get_lead_by_session(session_id)
        if not lead:
            return None
        return lead.model_dump()

    async def _get_brief_dict(self, session_id: str) -> Optional[Dict[str, Any]]:
        brief = await db.get_brief_by_session(session_id)
        if not brief:
            return None
        return brief.model_dump()

    async def _build_context(self, session_id: str) -> Dict[str, Any]:
        session = await db.get_session(session_id)
        lead = await db.get_lead_by_session(session_id)
        messages = await db.get_session_messages(session_id)
        session_dict = session.model_dump() if session else None
        lead_dict = lead.model_dump() if lead else None
        transcript = [m.model_dump() for m in messages]
        return {"session": session_dict, "lead": lead_dict, "messages": transcript}

    def _render(self, event_type: str, reason: str, context: Dict[str, Any], payload: Dict[str, Any]) -> tuple[str, str]:
        session = context.get("session") or {}
        lead = context.get("lead") or {}
        messages = context.get("messages") or []
        score = _score(lead.get("qualification_score"))
        qualified = _is_qualified(score)
        title_map = {
            EVENT_ESCALATION: "Escalated conversation",
            EVENT_COMPLETED_QUALIFIED: "Completed qualified conversation",
            EVENT_ABANDONED_LEAD: "Abandoned lead",
        }
        title = title_map.get(event_type, event_type)
        subject_name = _clean(lead.get("name")) or _clean(lead.get("email")) or "Unknown visitor"
        subject = f"[Abacus Chatbot] {title}: {subject_name} ({(session.get('id') or '')[:8]})"
        rows = [
            ("Event type", title),
            ("Event reason", _clean(reason)),
            ("Session ID", _clean(session.get("id"))),
            ("Session status", _clean(session.get("status"))),
            ("Source page", _clean(session.get("source_page"))),
            ("Visitor name", _clean(lead.get("name"))),
            ("Visitor email", _clean(lead.get("email"))),
            ("Visitor phone", _clean(lead.get("phone"))),
            ("Company", _clean(lead.get("company"))),
            ("Business type", _clean(lead.get("business_type"))),
            ("Service interest", _clean(lead.get("service_interest"))),
            ("Business requirement", _clean(lead.get("pain_point")) or _clean(lead.get("goals")) or _clean(lead.get("current_state"))),
            ("Pain point", _clean(lead.get("pain_point"))),
            ("Goals", _clean(lead.get("goals"))),
            ("Current state", _clean(lead.get("current_state"))),
            ("Budget", _clean(lead.get("budget_band"))),
            ("Timeline", _clean(lead.get("timeline"))),
            ("Decision maker", _clean(lead.get("decision_maker"))),
            ("Qualification score", f"{score:.0f}/100"),
            ("Qualification status", "Qualified" if qualified else "Below threshold"),
            ("Summary", _clean(lead.get("transcript_summary")) or _clean(session.get("summary"))),
            ("Recommended next action", _clean(lead.get("next_step")) or _clean(session.get("next_step")) or self._default_next_action(event_type, qualified)),
            ("Escalation reason", _clean(reason) if event_type == EVENT_ESCALATION else ""),
            ("Admin session", admin_session_url(session.get("id"))),
            ("Started at", _clean(session.get("started_at"))),
            ("Ended at", _clean(session.get("ended_at"))),
        ]
        lines = ["Abacus chatbot internal notification", "", "DETAILS"]
        for label, value in rows:
            lines.append(f"- {label}: {value or '(not provided)'}")
        lines.append("")
        lines.append("FULL TRANSCRIPT")
        if messages:
            for msg in messages:
                ts = _clean(msg.get("timestamp")) or "(no timestamp)"
                role = _clean(msg.get("role")).upper() or "UNKNOWN"
                content = (msg.get("content") or "").strip()
                lines.append(f"[{ts}] {role}: {content}")
        else:
            lines.append("(no transcript messages persisted)")
        body = "\n".join(lines)

        html_rows = "".join(
            f"<tr><th style='text-align:left;padding:4px 8px;border-bottom:1px solid #eee;vertical-align:top'>{html.escape(label)}</th>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #eee;white-space:pre-wrap'>{html.escape(value or '(not provided)')}</td></tr>"
            for label, value in rows
        )
        if messages:
            transcript_html = "".join(
                "<p style='margin:0 0 10px 0'>"
                f"<strong>{html.escape(_clean(m.get('timestamp')) or '(no timestamp)')}</strong> "
                f"<em>{html.escape(_clean(m.get('role')).upper() or 'UNKNOWN')}</em><br>"
                f"<span style='white-space:pre-wrap'>{html.escape((m.get('content') or '').strip())}</span>"
                "</p>"
                for m in messages
            )
        else:
            transcript_html = "<p>(no transcript messages persisted)</p>"
        html_body = (
            "<html><body style='font-family:Arial,sans-serif;line-height:1.4;color:#111'>"
            f"<h2>{html.escape(title)}</h2>"
            f"<p style='white-space:pre-wrap'>{html.escape(reason)}</p>"
            f"<table style='border-collapse:collapse;width:100%;max-width:980px'>{html_rows}</table>"
            "<h3>Full transcript</h3>"
            f"{transcript_html}"
            "<p style='color:#666;font-size:12px'>Delivery status note: provider acceptance indicates the email provider accepted the request, not confirmed inbox delivery.</p>"
            "</body></html>"
        )
        # store html as body; EmailService sends as html and also text=body. Include plain text fallback at top.
        combined = body + "\n\n<!--HTML-->\n" + html_body
        return subject, combined

    @staticmethod
    def _default_next_action(event_type: str, qualified: bool) -> str:
        if event_type == EVENT_ESCALATION:
            return "Review transcript and contact the visitor promptly."
        if event_type == EVENT_COMPLETED_QUALIFIED:
            return "Review qualified conversation and follow up with the visitor."
        if event_type == EVENT_ABANDONED_LEAD:
            return "Review abandoned lead and follow up while context is fresh."
        return "Review conversation."


notification_service = NotificationService()
