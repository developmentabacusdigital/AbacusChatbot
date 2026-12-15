import asyncio
from types import SimpleNamespace

import pytest

from app import database as dbmod
from app.chat_orchestrator import ChatOrchestrator
from app.config import settings
from app.database import db
from app.email_service import EmailService
from app.lead_qualifier import QUALIFICATION_THRESHOLD
from app.models import LeadRecord, SessionRecord, SessionStatus, SurfaceType
from app.notification_service import notification_service, TEAM_INBOX, EVENT_ESCALATION, EVENT_COMPLETED_QUALIFIED, EVENT_ABANDONED_LEAD


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")


class FakeHTTPClient:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers, "json": json})
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


async def _seed_session(session_id="s1", *, status=SessionStatus.ACTIVE, surface=SurfaceType.PUBLIC, source_page="https://example.com/page"):
    await db.create_session(SessionRecord(
        id=session_id,
        status=status,
        surface=surface,
        source_page=source_page,
        consent_given=True,
    ))
    await db.save_message(dbmod.MessageRecord(session_id=session_id, role="user", content="I need a chatbot for my clinic", timestamp="2026-01-01T10:00:00"))
    await db.save_message(dbmod.MessageRecord(session_id=session_id, role="assistant", content="What is your timeline?", timestamp="2026-01-01T10:00:05"))
    await db.save_message(dbmod.MessageRecord(session_id=session_id, role="user", content="We need it in 2 weeks and budget is $5000", timestamp="2026-01-01T10:01:00"))


async def _seed_lead(session_id="s1", **overrides):
    data = dict(
        session_id=session_id,
        name="Jane Doe",
        email="jane@example.com",
        phone="+15550001111",
        company="Acme Health",
        business_type="Clinic",
        pain_point="Need chatbot for appointment booking",
        service_interest="AI chatbot",
        budget_band="1000-5000",
        timeline="2 weeks",
        decision_maker=True,
        qualification_score=QUALIFICATION_THRESHOLD,
        transcript_summary="Visitor wants a chatbot for appointment booking.",
        next_step="Book discovery call",
    )
    data.update(overrides)
    lead = LeadRecord(**data)
    await db.create_or_update_lead(lead)
    return lead


@pytest.mark.asyncio
async def test_public_escalation_without_email_sends_team_notification(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "email_from", "Abacus <hello@abacusdigital.net>")
    monkeypatch.setattr(settings, "email_reply_to", "reply@abacusdigital.net")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("esc1")
    await _seed_lead("esc1", email=None, name=None, phone=None, qualification_score=0.0)

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_123"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    await notification_service.notify_escalation("esc1", reason="Visitor asked for a human", source="public")

    events = await db.get_notification_events_for_session("esc1")
    assert len(events) == 1
    ev = events[0]
    assert ev["event_type"] == EVENT_ESCALATION
    assert ev["recipient_email"] == TEAM_INBOX
    assert ev["status"] == "accepted"
    assert ev["provider_message_id"] == "re_123"
    sent = svc._client.calls[0]["json"]
    assert sent["to"] == [TEAM_INBOX]
    assert "Escalated conversation" in sent["subject"]
    assert "Visitor asked for a human" in sent["text"]
    assert "I need a chatbot for my clinic" in sent["text"]
    assert "2026-01-01T10:00:00" in sent["text"]
    assert "USER:" in sent["text"]
    assert "provider acceptance" in sent["html"].lower()


@pytest.mark.asyncio
async def test_public_escalation_with_email_includes_full_details(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("esc2")
    await _seed_lead("esc2", email="jane@example.com", name="Jane Doe", qualification_score=0.2)

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_456"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    await notification_service.notify_escalation("esc2", reason="Needs human")

    events = await db.get_notification_events_for_session("esc2")
    assert len(events) == 1
    assert events[0]["status"] == "accepted"
    body = svc._client.calls[0]["json"]["text"]
    assert "jane@example.com" in body
    assert "Jane Doe" in body
    assert "Acme Health" in body
    assert "Need chatbot for appointment booking" in body
    assert "We need it in 2 weeks and budget is $5000" in body
    assert "Recommended next action" in body
    assert "/admin/sessions/esc2" in body


@pytest.mark.asyncio
async def test_authenticated_client_escalation_preserves_account_manager_and_team(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    monkeypatch.setattr(settings, "account_manager_email", "am@abacusdigital.net")

    await _seed_session("esc3", surface=SurfaceType.CLIENT)
    await db._pool.execute("INSERT INTO clients (id,email,name,company,account_manager_email,active,created_at) VALUES ($1,$2,$3,$4,$5,TRUE,$6) ON CONFLICT (id) DO NOTHING",
                           "c1","client@example.com","Client Person","ClientCo","manager@example.com","2026-01-01T00:00:00")

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_mgr"}), FakeResponse(200, {"id": "re_team"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    monkeypatch.setattr("app.client_support.email_service", svc)

    from app.client_support import client_support
    from app.models import ConversationState
    state = ConversationState(session_id="esc3", client_id="c1", client_name="Client Person", client_company="ClientCo", messages=[{"role":"user","content":"I need help"},{"role":"assistant","content":"Sure"}])
    result = await client_support.escalate(state, reason="Billing issue")

    assert result["escalated"] is True
    recipients = [c["json"]["to"][0] for c in svc._client.calls]
    assert "manager@example.com" in recipients
    assert TEAM_INBOX in recipients
    events = await db.get_notification_events_for_session("esc3")
    assert any(e["recipient_email"] == TEAM_INBOX and e["status"] == "accepted" for e in events)


@pytest.mark.asyncio
async def test_completed_qualified_conversation_notifies(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("done1")
    await _seed_lead("done1", qualification_score=QUALIFICATION_THRESHOLD)

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_done"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    orch = ChatOrchestrator()
    async def fake_summary(session_id): return {"summary":"Summary","next_step":"Follow up","service_interest":"AI chatbot"}
    async def fake_sync(session_id): return {"synced": False}
    monkeypatch.setattr(orch, "_summarize_session", fake_summary)
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", fake_sync)

    result = await orch.finalize_session("done1", SessionStatus.COMPLETED)
    assert result["finalized"] is True
    events = await db.get_notification_events_for_session("done1")
    assert len(events) == 1
    assert events[0]["event_type"] == EVENT_COMPLETED_QUALIFIED
    assert events[0]["status"] == "accepted"


async def _async_return(value):
    return value


@pytest.mark.asyncio
async def test_below_threshold_completed_does_not_notify(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("done2")
    await _seed_lead("done2", qualification_score=QUALIFICATION_THRESHOLD - 0.01)

    svc = EmailService()
    svc._client = FakeHTTPClient([])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return({"summary":"S","next_step":"N","service_interest":None}))
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", lambda session_id: _async_return({"synced": False}))

    await orch.finalize_session("done2", SessionStatus.COMPLETED)
    events = await db.get_notification_events_for_session("done2")
    assert events == []
    assert svc._client.calls == []


@pytest.mark.asyncio
async def test_abandoned_qualified_notifies(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("ab1")
    await _seed_lead("ab1", qualification_score=QUALIFICATION_THRESHOLD, email=None)

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_ab1"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return(None))
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", lambda session_id: _async_return({"synced": False}))
    await orch.finalize_session("ab1", SessionStatus.ABANDONED)

    events = await db.get_notification_events_for_session("ab1")
    assert len(events) == 1
    assert events[0]["event_type"] == EVENT_ABANDONED_LEAD
    assert events[0]["status"] == "accepted"


@pytest.mark.asyncio
async def test_abandoned_below_threshold_with_valid_email_and_requirement_notifies(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("ab2")
    await _seed_lead("ab2", qualification_score=0.1, email="valid@example.com", pain_point="Need booking automation for dental clinic")

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_ab2"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return(None))
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", lambda session_id: _async_return({"synced": False}))

    await orch.finalize_session("ab2", SessionStatus.ABANDONED)
    events = await db.get_notification_events_for_session("ab2")
    assert len(events) == 1
    assert events[0]["event_type"] == EVENT_ABANDONED_LEAD


@pytest.mark.asyncio
async def test_abandoned_with_email_but_no_genuine_requirement_does_not_notify(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("ab3")
    await _seed_lead("ab3", qualification_score=0.0, email="valid@example.com", pain_point=None, service_interest=None, transcript_summary=None, goals=None, current_state=None)

    svc = EmailService()
    svc._client = FakeHTTPClient([])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return(None))
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", lambda session_id: _async_return({"synced": False}))

    await orch.finalize_session("ab3", SessionStatus.ABANDONED)
    assert await db.get_notification_events_for_session("ab3") == []


@pytest.mark.asyncio
async def test_empty_greeting_only_conversation_does_not_notify(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await db.create_session(SessionRecord(id="ab4", status=SessionStatus.ACTIVE, surface=SurfaceType.PUBLIC, consent_given=True))
    await db.save_message(dbmod.MessageRecord(session_id="ab4", role="user", content="hi", timestamp="2026-01-01T10:00:00"))
    await db.save_message(dbmod.MessageRecord(session_id="ab4", role="assistant", content="Hello!", timestamp="2026-01-01T10:00:01"))
    svc = EmailService()
    svc._client = FakeHTTPClient([])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return(None))
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", lambda session_id: _async_return({"synced": False}))
    await orch.finalize_session("ab4", SessionStatus.ABANDONED)
    assert await db.get_notification_events_for_session("ab4") == []


@pytest.mark.asyncio
async def test_duplicate_event_prevention(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("dup1")
    await _seed_lead("dup1")
    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_dup"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    await notification_service.notify_escalation("dup1", reason="A")
    await notification_service.notify_escalation("dup1", reason="B")
    events = await db.get_notification_events_for_session("dup1")
    assert len(events) == 1
    assert len(svc._client.calls) == 1


@pytest.mark.asyncio
async def test_concurrent_processing_only_sends_once(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("conc1")
    await _seed_lead("conc1")
    event = await db.create_notification_event(session_id="conc1", event_type=EVENT_ESCALATION, recipient_email=TEAM_INBOX, payload={"reason":"x"})
    assert event is not None

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_conc"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    results = await asyncio.gather(
        notification_service.process_pending(limit=10),
        notification_service.process_pending(limit=10),
    )
    events = await db.get_notification_events_for_session("conc1")
    assert len(events) == 1
    assert events[0]["status"] == "accepted"
    assert len(svc._client.calls) == 1
    assert sum(r["accepted"] for r in results) == 1


@pytest.mark.asyncio
async def test_resend_403_is_permanent_failure(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("f1")
    await _seed_lead("f1")
    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(403, {"message":"Forbidden"}, text="Forbidden")])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    await notification_service.notify_escalation("f1", reason="test")
    events = await db.get_notification_events_for_session("f1")
    assert events[0]["status"] in {"failed", "dead_letter"}
    assert "403" in (events[0].get("last_error") or "")
    assert events[0]["provider_message_id"] is None


@pytest.mark.asyncio
async def test_transient_failure_then_retry_succeeds(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("r1")
    await _seed_lead("r1")
    svc = EmailService()
    svc._client = FakeHTTPClient([RuntimeError("timeout"), FakeResponse(200, {"id": "re_retry"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    await notification_service.notify_escalation("r1", reason="test")
    events = await db.get_notification_events_for_session("r1")
    assert events[0]["status"] == "failed"
    assert events[0]["next_retry_at"] is not None

    await db._pool.execute("UPDATE notification_events SET next_retry_at='2000-01-01T00:00:00' WHERE session_id='r1'")
    await notification_service.process_pending(limit=10)
    events = await db.get_notification_events_for_session("r1")
    assert events[0]["status"] == "accepted"
    assert events[0]["provider_message_id"] == "re_retry"
    assert events[0]["attempt_count"] >= 2


@pytest.mark.asyncio
async def test_interrupted_processing_recovered_by_stale_claim(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("stale1")
    await _seed_lead("stale1")
    event = await db.create_notification_event(session_id="stale1", event_type=EVENT_ESCALATION, recipient_email=TEAM_INBOX, payload={"reason":"x"})
    await db._pool.execute("UPDATE notification_events SET status='processing', claimed_at='2000-01-01T00:00:00', attempt_count=1, updated_at='2000-01-01T00:00:00' WHERE id=$1", event["id"])

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_stale"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)

    result = await notification_service.process_pending(limit=10)
    assert result["accepted"] == 1
    events = await db.get_notification_events_for_session("stale1")
    assert events[0]["status"] == "accepted"


@pytest.mark.asyncio
async def test_notification_failure_does_not_block_completion(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("nb1")
    await _seed_lead("nb1", qualification_score=QUALIFICATION_THRESHOLD)

    svc = EmailService()
    svc._client = FakeHTTPClient([RuntimeError("provider down")])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return({"summary":"S","next_step":"N","service_interest":None}))
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", lambda session_id: _async_return({"synced": False}))

    result = await orch.finalize_session("nb1", SessionStatus.COMPLETED)
    assert result["finalized"] is True
    session = await db.get_session("nb1")
    assert session.status == SessionStatus.COMPLETED
    events = await db.get_notification_events_for_session("nb1")
    assert len(events) == 1
    assert events[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_crm_failure_does_not_prevent_notification(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")
    await _seed_session("crm1")
    await _seed_lead("crm1", qualification_score=QUALIFICATION_THRESHOLD)

    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(200, {"id": "re_crm"})])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    orch = ChatOrchestrator()
    monkeypatch.setattr(orch, "_summarize_session", lambda session_id: _async_return({"summary":"S","next_step":"N","service_interest":None}))
    async def boom(session_id): raise RuntimeError("crm down")
    monkeypatch.setattr("app.chat_orchestrator.crm_sync.sync_session", boom)

    result = await orch.finalize_session("crm1", SessionStatus.COMPLETED)
    assert result["finalized"] is True
    assert result["crm"]["synced"] is False
    events = await db.get_notification_events_for_session("crm1")
    assert len(events) == 1
    assert events[0]["status"] == "accepted"


@pytest.mark.asyncio
async def test_concurrent_workers_cannot_claim_same_pending_event(database):
    # Two workers claiming pending rows concurrently must not double-claim the same event.
    await _seed_session("claim1")
    await _seed_lead("claim1", qualification_score=90, email="claim@example.com", pain_point="Need SEO growth plan")

    event = await db.create_notification_event(
        session_id="claim1",
        event_type=EVENT_COMPLETED_QUALIFIED,
        recipient_email=TEAM_INBOX,
        payload={"reason": "claim test"},
    )
    assert event is not None

    results = await asyncio.gather(
        db.claim_pending_notification_events(limit=1),
        db.claim_pending_notification_events(limit=1),
    )
    claimed_ids = [row["id"] for batch in results for row in batch]
    assert claimed_ids.count(event["id"]) == 1
    assert len(claimed_ids) == 1

    events = await db.get_notification_events_for_session("claim1")
    assert len(events) == 1
    assert events[0]["status"] == "processing"
    assert int(events[0]["attempt_count"]) == 1


@pytest.mark.asyncio
async def test_http_400_is_permanent_and_429_is_retryable(database, monkeypatch):
    monkeypatch.setattr(settings, "email_provider", "resend")
    monkeypatch.setattr(settings, "resend_api_key", "test-key")
    monkeypatch.setattr(settings, "lead_notification_email", "")

    await _seed_session("code400")
    await _seed_lead("code400", qualification_score=QUALIFICATION_THRESHOLD, pain_point="Need automation")
    svc = EmailService()
    svc._client = FakeHTTPClient([FakeResponse(400, text='{"message":"Bad request"}')])
    monkeypatch.setattr("app.notification_service.email_service", svc)
    await notification_service.notify_completed_or_abandoned("code400", final_status="completed")
    events = await db.get_notification_events_for_session("code400")
    assert len(events) == 1
    assert events[0]["status"] == "dead_letter"
    assert events[0]["next_retry_at"] is None
    assert "HTTP 400" in (events[0]["last_error"] or "")

    await _seed_session("code429")
    await _seed_lead("code429", qualification_score=QUALIFICATION_THRESHOLD, pain_point="Need automation")
    svc2 = EmailService()
    svc2._client = FakeHTTPClient([FakeResponse(429, text='{"message":"Rate limit"}')])
    monkeypatch.setattr("app.notification_service.email_service", svc2)
    await notification_service.notify_completed_or_abandoned("code429", final_status="completed")
    events2 = await db.get_notification_events_for_session("code429")
    assert len(events2) == 1
    assert events2[0]["status"] == "failed"
    assert events2[0]["next_retry_at"] is not None
    assert "HTTP 429" in (events2[0]["last_error"] or "")
