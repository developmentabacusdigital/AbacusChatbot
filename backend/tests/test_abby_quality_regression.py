"""
Regression benchmark suite for Abby conversation quality, relevance,
conversational continuity, anti-repetition, and factual grounding.

All tests use mocked model/retrieval/DB dependencies (no live API calls,
no Postgres required).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import chat_orchestrator as co_mod
from app import intake_agent as ia_mod
from app import lead_qualifier as lq_mod
from app import rag_engine as rag_mod
from app.chat_orchestrator import ChatOrchestrator
from app.evidence_validator import EvidenceValidator
from app.models import ChatRequest, ConversationState, Intent


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _make_fake_db():
    db = SimpleNamespace()
    db.get_session = AsyncMock(return_value=SimpleNamespace(session_id="s1"))
    db.create_session = AsyncMock(return_value=None)
    db.update_session = AsyncMock(return_value=None)
    db.save_message = AsyncMock(return_value=None)
    db.update_lead_fields = AsyncMock(return_value=None)
    db.increment_session_messages = AsyncMock(return_value=None)
    db.get_lead_by_session = AsyncMock(return_value=None)
    db.get_messages = AsyncMock(return_value=[])
    db.get_visitor_memory = AsyncMock(return_value=None)
    return db


@pytest.fixture
def patched_orchestrator(monkeypatch):
    """Return a fresh ChatOrchestrator with DB, notifications, and CRM mocked."""
    fake_db = _make_fake_db()
    monkeypatch.setattr(co_mod, "db", fake_db)
    monkeypatch.setattr(co_mod, "notification_service", SimpleNamespace(
        notify_new_lead=AsyncMock(return_value=None),
        notify_escalation=AsyncMock(return_value=None),
    ))
    monkeypatch.setattr(co_mod, "crm_sync", SimpleNamespace(
        sync_session=AsyncMock(return_value=None),
    ))
    monkeypatch.setattr(co_mod, "_redis_client", None)
    rag_mod._REPLY_CACHE.clear()
    orch = ChatOrchestrator()
    orch._maybe_generate_title = AsyncMock(return_value=None)
    return orch, fake_db


def _make_state(session_id="s1", messages=None, **kwargs):
    state = ConversationState(session_id=session_id, consent_shown=True, consent_given=True)
    if messages:
        state.messages = list(messages)
        state.message_count = len(messages)
    for k, v in kwargs.items():
        setattr(state, k, v)
    return state


# ---------------------------------------------------------------------------
# 1. Direct factual questions (concise 1-2 sentences, not bloated by shape_guard)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_1_direct_factual_question_stays_concise(patched_orchestrator, monkeypatch):
    orch, _ = patched_orchestrator
    state = _make_state(title="Cybersecurity inquiry")
    orch._sessions["s1"] = state

    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUESTION, "confidence": 0.95, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(return_value={
            "answer": "Yes, we offer Cybersecurity services to protect your web infrastructure.",
            "sources": ["Cybersecurity"],
            "source_link": {"label": "Abacus Digital services", "url": "https://www.abacusdigital.net/all-services"},
            "model_used": "google/gemini-3.5-flash",
            "cost": 0.001,
            "grounded": True,
        })
    ))
    # Ensure shape_guard does NOT call llm_router.generate to pad a concise factual RAG answer
    gen_spy = AsyncMock(side_effect=AssertionError("shape_guard should not pad RAG QUESTION"))
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=True, generate=gen_spy))

    resp = await orch.process_message(ChatRequest(session_id="s1", message="Do you offer cybersecurity?"))
    assert "Cybersecurity" in resp.message
    assert gen_spy.call_count == 0


# ---------------------------------------------------------------------------
# 2. Multi-part business questions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_2_multipart_business_question_triggers_partial_regen(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[
        {"text": "We offer Cybersecurity and Web Design & Development for SMBs.", "score": 0.85, "metadata": {"service": "Cybersecurity"}},
    ]))

    drafts = iter([
        {"content": "We offer Cybersecurity for small and mid-sized businesses.", "model_used": "m1", "cost": 0.001},
        {"content": "We offer Cybersecurity and Web Design & Development, and both are tailored for SMBs.", "model_used": "m1", "cost": 0.001},
    ])
    monkeypatch.setattr(rag_mod.llm_router, "generate", AsyncMock(side_effect=lambda **kw: next(drafts)))

    rel_results = iter([
        {"relevance": "partial", "checked": True, "confidence": 0.9, "reason": "Missed web design part", "cost": 0.0},
        {"relevance": "specific", "checked": True, "confidence": 0.95, "reason": "Covers both parts", "cost": 0.0},
    ])
    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=AsyncMock(return_value={"status": "supported", "confidence": 0.95, "safe_answer": "", "cost": 0.0}),
        validate_relevance=AsyncMock(side_effect=lambda **kw: next(rel_results)),
    ))

    res = await rag_mod.rag_engine.answer("Do you offer cybersecurity and web design?")
    assert res["grounded"] is True
    assert "Web Design & Development" in res["answer"]
    assert "Cybersecurity" in res["answer"]


# ---------------------------------------------------------------------------
# 3. Follow-up questions that depend on previous answers
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_3_followup_question_enriches_retrieval_and_bypasses_stale_cache(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    search_calls = []

    async def fake_search(**kwargs):
        search_calls.append(kwargs["query"])
        return [{"text": "Our Cybersecurity service covers audits and hardening.", "score": 0.8, "metadata": {"service": "Cybersecurity"}}]

    monkeypatch.setattr(rag_mod.vector_store, "search", fake_search)
    monkeypatch.setattr(rag_mod.llm_router, "generate", AsyncMock(
        return_value={"content": "It covers security audits and web hardening.", "model_used": "m1", "cost": 0.001}
    ))
    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=AsyncMock(return_value={"status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0}),
        validate_relevance=AsyncMock(return_value={"relevance": "specific", "checked": True, "confidence": 0.9, "cost": 0.0}),
    ))

    # First standalone query populates cache
    await rag_mod.rag_engine.answer("How does that work?")
    # Follow-up in a conversation with Cybersecurity history must NOT hit stale cache
    history = [
        {"role": "user", "content": "Tell me about your cybersecurity service"},
        {"role": "assistant", "content": "We offer Cybersecurity for SMBs."},
    ]
    res = await rag_mod.rag_engine.answer("How does that work?", conversation_history=history)
    assert res.get("cache_hit") is not True
    assert len(search_calls) == 2
    assert "cybersecurity" in search_calls[1].lower()


# ---------------------------------------------------------------------------
# 4. Visitor corrections and frustration
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_4_visitor_correction_and_frustration_not_overwritten_by_intake_fallback(monkeypatch):
    agent = ia_mod.IntakeAgent()
    state = _make_state(
        in_intake=True,
        intake_data={"goals": "more leads", "current_state": "outdated site"},
        messages=[
            {"role": "user", "content": "We need a new website to get more leads"},
            {"role": "assistant", "content": "What's your budget range?"},
        ],
    )
    monkeypatch.setattr(ia_mod.rag_engine, "retrieve_context", AsyncMock(return_value=""))
    monkeypatch.setattr(ia_mod.llm_router, "generate_json", AsyncMock(return_value={
        "data": {
            "response": "I apologize for the confusion — I've noted your goal is more leads. What timeline are you aiming for?",
            "extracted": {},
            "discovery_complete": False,
            "suggested_replies": ["1-2 months", "3-6 months"],
        },
        "model_used": "m1",
        "cost": 0.001,
    }))

    turn = await agent.run_turn("I already told you my goal, stop repeating yourself!", state)
    assert "apologize" in turn["response"].lower()


# ---------------------------------------------------------------------------
# 5. Questions unrelated to qualification
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_5_company_services_question_does_not_hijack_with_qualification(patched_orchestrator, monkeypatch):
    orch, _ = patched_orchestrator
    state = _make_state(title="Cybersecurity inquiry")
    orch._sessions["s1"] = state

    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUESTION, "confidence": 0.95, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=False))

    resp = await orch.process_message(ChatRequest(session_id="s1", message="What services do you offer?"))
    assert "what kind of business are you running" not in resp.message.lower()


# ---------------------------------------------------------------------------
# 6. Previously answered lead information
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_6_previously_answered_lead_info_synced_to_qualifier(monkeypatch):
    state = _make_state(
        intake_data={"business_type": "Manufacturing", "name": "Alex"},
        qualification_data={},
    )
    captured_prompt = {}

    async def fake_gen_json(**kwargs):
        captured_prompt["system"] = kwargs["messages"][0]["content"]
        return {
            "data": {
                "response": "Got it, Alex — what's the main challenge you're hoping to solve?",
                "extracted_data": {},
                "enough_data_for_booking": False,
                "suggested_replies": [],
            },
            "model_used": "m1",
            "cost": 0.001,
        }

    monkeypatch.setattr(lq_mod.llm_router, "generate_json", fake_gen_json)
    qualifier = lq_mod.LeadQualifier()
    await qualifier.qualify("We want to automate quoting", state)

    assert "Manufacturing" in captured_prompt["system"]
    assert "Alex" in captured_prompt["system"]
    assert "business_type: What type of business" not in captured_prompt["system"]


# ---------------------------------------------------------------------------
# 7 & 8. Repeated assistant responses & repeated intake questions
# ---------------------------------------------------------------------------

def test_7_and_8_repetition_detection_catches_openings_and_repeated_questions():
    orch = ChatOrchestrator.__new__(ChatOrchestrator)
    state = _make_state(messages=[
        {"role": "user", "content": "Tell me about web design"},
        {"role": "assistant", "content": "We build conversion-focused websites for SMBs. What timeline are you aiming for?"},
    ])
    # Repeated opening sentence
    assert orch._is_repeated_reply(
        state,
        "We build conversion-focused websites for SMBs. Let me know if you want to chat.",
        "What else?",
    ) is True
    # Repeated question
    assert orch._is_repeated_reply(
        state,
        "Sure thing. What timeline are you aiming for?",
        "Ok",
    ) is True


# ---------------------------------------------------------------------------
# 9. RAG relevance failure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_9_rag_off_topic_draft_rejected_when_regen_also_off_topic(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[
        {"text": "We offer Web Design & Development.", "score": 0.7, "metadata": {"service": "Web Design"}},
    ]))
    monkeypatch.setattr(rag_mod.llm_router, "generate", AsyncMock(
        return_value={"content": "We offer Web Design & Development for businesses.", "model_used": "m1", "cost": 0.001}
    ))
    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=AsyncMock(return_value={"status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0}),
        validate_relevance=AsyncMock(return_value={"relevance": "off_topic", "checked": True, "confidence": 0.9, "cost": 0.0}),
    ))

    res = await rag_mod.rag_engine.answer("Do you have SOC2 Type II certification?")
    assert res["grounded"] is False
    assert res["answer"] == rag_mod.NO_ANSWER_RESPONSE


# ---------------------------------------------------------------------------
# 10. Relevance validator exceptions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_10_relevance_validator_exception_does_not_silently_approve():
    # Exception path
    router_err = SimpleNamespace(generate_json=AsyncMock(side_effect=RuntimeError("LLM timeout")))
    res_err = await EvidenceValidator(router=router_err).validate_relevance("Do you have SOC2?", "We offer web design.", [])
    assert res_err["relevance"] == "unchecked"
    assert res_err["checked"] is False

    # Malformed non-dict payload path
    router_bad = SimpleNamespace(generate_json=AsyncMock(return_value={"data": "not a dict", "model_used": "m1", "cost": 0.0}))
    res_bad = await EvidenceValidator(router=router_bad).validate_relevance("Do you have SOC2?", "We offer web design.", [])
    assert res_bad["relevance"] == "unchecked"
    assert res_bad["checked"] is False

    # Invalid relevance enum value path
    router_inv = SimpleNamespace(generate_json=AsyncMock(return_value={"data": {"relevance": "maybe"}, "model_used": "m1", "cost": 0.0}))
    res_inv = await EvidenceValidator(router=router_inv).validate_relevance("Do you have SOC2?", "We offer web design.", [])
    assert res_inv["relevance"] == "unchecked"
    assert res_inv["checked"] is False


# ---------------------------------------------------------------------------
# 11. Regenerated answer relevance
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_11_regenerated_answer_is_rechecked_for_relevance(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[
        {"text": "We build custom web apps and AI workflows.", "score": 0.8, "metadata": {"service": "Engineering"}},
    ]))
    monkeypatch.setattr(rag_mod.llm_router, "generate", AsyncMock(
        return_value={"content": "We work across seven service areas.", "model_used": "m1", "cost": 0.001}
    ))
    rel_calls = []

    async def fake_val_rel(**kwargs):
        rel_calls.append(kwargs["draft_answer"])
        return {"relevance": "generic", "checked": True, "confidence": 0.9, "cost": 0.0}

    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=AsyncMock(return_value={"status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0}),
        validate_relevance=fake_val_rel,
    ))

    res = await rag_mod.rag_engine.answer("What kind of custom software do you build?")
    # Must have been called for BOTH initial draft and regenerated draft
    assert len(rel_calls) == 2
    # Unacceptable generic draft after failed regen must return safe fallback, not generic text
    assert res["grounded"] is False
    assert res["answer"] == rag_mod.NO_ANSWER_RESPONSE


# ---------------------------------------------------------------------------
# 12. Repetition regeneration failure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_12_repetition_regen_failure_does_not_return_repetitive_reply(patched_orchestrator, monkeypatch):
    orch, _ = patched_orchestrator
    repeated_text = "We work with small and mid-sized businesses on digital growth. How can I help?"
    state = _make_state(messages=[
        {"role": "user", "content": "Tell me about Abacus"},
        {"role": "assistant", "content": repeated_text},
    ])
    orch._sessions["s1"] = state

    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUESTION, "confidence": 0.9, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(return_value={
            "answer": repeated_text,
            "sources": ["Abacus"],
            "source_link": None,
            "model_used": "m1",
            "cost": 0.001,
            "grounded": True,
        })
    ))
    # Simulate _regenerate_without_repetition failing (returning error/None)
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(
        configured=True,
        generate=AsyncMock(side_effect=RuntimeError("provider down")),
    ))

    resp = await orch.process_message(ChatRequest(session_id="s1", message="What else?"))
    assert resp.message != repeated_text


# ---------------------------------------------------------------------------
# 13. Generic fallback loops
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_13_generic_fallback_loop_is_broken(patched_orchestrator, monkeypatch):
    orch, _ = patched_orchestrator
    state = _make_state(messages=[
        {"role": "user", "content": "What is your SLA?"},
        {"role": "assistant", "content": rag_mod.NO_ANSWER_RESPONSE},
    ])
    orch._sessions["s1"] = state

    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUESTION, "confidence": 0.9, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(return_value=rag_mod.RAGEngine._no_answer_result())
    ))
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=False))

    resp = await orch.process_message(ChatRequest(session_id="s1", message="Do you have an office in Paris?"))
    assert resp.message != rag_mod.NO_ANSWER_RESPONSE


# ---------------------------------------------------------------------------
# 14. Missing evidence and unsupported claims
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_14_missing_evidence_fails_closed(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[]))
    res = await rag_mod.rag_engine.answer("Do you guarantee #1 Google rankings in 30 days?")
    assert res["grounded"] is False
    assert res["answer"] == rag_mod.NO_ANSWER_RESPONSE


# ---------------------------------------------------------------------------
# 15. Explicit repeat request bypasses false-positive anti-repetition
# ---------------------------------------------------------------------------

def test_15_explicit_repeat_request_not_blocked():
    orch = ChatOrchestrator.__new__(ChatOrchestrator)
    reply = "We are based in Kolkata, India, and work remotely with clients in the US and Europe."
    state = _make_state(messages=[
        {"role": "user", "content": "Where are you located?"},
        {"role": "assistant", "content": reply},
    ])
    assert orch._is_repeated_reply(state, reply, "Sorry, can you repeat that?") is False


@pytest.mark.asyncio
async def test_16_compound_question_guard_does_not_overwrite_rag_answer(patched_orchestrator, monkeypatch):
    orch, _ = patched_orchestrator
    state = _make_state(title="Compound RAG question")
    orch._sessions["s1"] = state

    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUESTION, "confidence": 0.95, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(return_value={
            "answer": "Yes, we offer Cybersecurity services. We don't publish SLA guarantees here, so our team can walk through that on a call.",
            "sources": ["Cybersecurity"],
            "source_link": None,
            "model_used": "google/gemini-3.5-flash",
            "cost": 0.001,
            "grounded": True,
        })
    ))
    gen_spy = AsyncMock(side_effect=AssertionError("compound_question guard must not overwrite RAG QUESTION"))
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=True, generate=gen_spy))

    resp = await orch.process_message(
        ChatRequest(session_id="s1", message="Do you offer cybersecurity? What is your guaranteed SLA uptime?")
    )
    assert "Cybersecurity" in resp.message
    assert gen_spy.call_count == 0


def test_17_short_distinct_service_answers_not_flagged_as_repetition():
    orch = ChatOrchestrator.__new__(ChatOrchestrator)
    state = _make_state(messages=[
        {"role": "user", "content": "Do you offer cybersecurity?"},
        {"role": "assistant", "content": "Yes, we do offer Cybersecurity services."},
    ])
    assert orch._is_repeated_reply(
        state,
        "Yes, we do offer Engineering services.",
        "Do you offer engineering?",
    ) is False


@pytest.mark.asyncio
async def test_18_rephrased_deterministic_factual_question_still_returns_factual_answer(patched_orchestrator):
    orch, _ = patched_orchestrator
    state = _make_state()
    orch._sessions["s1"] = state

    resp1 = await orch.process_message(ChatRequest(session_id="s1", message="Where are you located?"))
    resp2 = await orch.process_message(ChatRequest(session_id="s1", message="Where are you based?"))
    assert "kolkata" in resp1.message.lower()
    assert "kolkata" in resp2.message.lower()


@pytest.mark.asyncio
async def test_19_process_message_handles_correction_without_unrelated_fallback(patched_orchestrator, monkeypatch):
    orch, _ = patched_orchestrator
    state = _make_state(
        in_intake=True,
        intake_data={"goals": "more leads", "current_state": "outdated site"},
        messages=[
            {"role": "user", "content": "We need a new website to get more leads"},
            {"role": "assistant", "content": "What's your budget range?"},
        ],
    )
    orch._sessions["s1"] = state

    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.PROJECT_INTAKE, "confidence": 0.9, "details": ""}
    ))
    monkeypatch.setattr(ia_mod.rag_engine, "retrieve_context", AsyncMock(return_value=""))
    monkeypatch.setattr(ia_mod.llm_router, "generate_json", AsyncMock(return_value={
        "data": {
            "response": "I hear you — I've noted that your main goal is generating more leads. What timeline works best for you?",
            "extracted": {},
            "discovery_complete": False,
            "suggested_replies": ["1-2 months", "3-6 months"],
        },
        "model_used": "m1",
        "cost": 0.001,
    }))
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=False))

    resp = await orch.process_message(
        ChatRequest(session_id="s1", message="I already told you my goal, stop repeating yourself!")
    )
    assert "generating more leads" in resp.message.lower()
