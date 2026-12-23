"""Focused regressions for approved company facts, proof retrieval, and routing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import chat_orchestrator as co_mod
from app import rag_engine as rag_mod
from app.chat_orchestrator import ChatOrchestrator
from app.company_profile import OFFICIAL_SERVICE_NAMES
from app.knowledge_base import get_knowledge_chunks
from app.models import ChatRequest, ConversationState, Intent
from app.site_crawler import SiteCrawler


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
    state = ConversationState(session_id="s1", consent_shown=True, consent_given=True)
    orch._sessions["s1"] = state
    return orch, fake_db


LOCATION_QUESTIONS = (
    "Where is Abacus based?",
    "Where is this company based?",
    "Where are you located?",
    "Where is your office?",
    "What's your headquarters?",
    "Where are you headquartered?",
    "What country are you in?",
    "Where do you operate from?",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("question", LOCATION_QUESTIONS)
async def test_every_location_phrase_wins_over_greeting_and_intake(
    patched_orchestrator, monkeypatch, question
):
    orch, _ = patched_orchestrator
    state = orch._sessions["s1"]
    state.in_intake = True
    classify = AsyncMock(return_value={
        "intent": Intent.PROJECT_INTAKE,
        "confidence": 0.99,
        "details": "forced intake",
    })
    monkeypatch.setattr(co_mod.intent_classifier, "classify", classify)
    intake_turn = AsyncMock(return_value={
        "response": "What kind of project are you looking to start?",
        "extracted": {},
        "model_used": "template",
        "cost": 0.0,
        "suggestions": [],
    })
    monkeypatch.setattr(co_mod.intake_agent, "run_turn", intake_turn)

    response = await orch.process_message(
        ChatRequest(session_id="s1", message=question)
    )
    lowered = response.message.lower()
    assert "kolkata, india" in lowered
    assert "us and europe" in lowered
    assert "what kind of project" not in lowered
    assert "what's the project" not in lowered
    assert "book a discovery call" not in lowered
    assert response.intent == "general"
    assert response.suggestions == []
    assert response.show_booking is False
    classify.assert_not_awaited()
    intake_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_location_answers_name_kolkata_and_suppress_qualification(patched_orchestrator):
    orch, _ = patched_orchestrator
    for question in (
        "Where is Abacus Digital based?",
        "Where is the company located?",
        "where r u located",
    ):
        response = await orch.process_message(
            ChatRequest(session_id="s1", message=question)
        )
        lowered = response.message.lower()
        assert "kolkata, india" in lowered
        assert "what's the project" not in lowered
        assert "book a discovery call" not in lowered
        assert "what kind of business" not in lowered
        assert response.suggestions == []
        assert response.show_booking is False


@pytest.mark.asyncio
async def test_company_identity_uses_approved_positioning_and_markets(patched_orchestrator):
    orch, _ = patched_orchestrator
    response = await orch.process_message(
        ChatRequest(session_id="s1", message="What does Abacus Digital do?")
    )
    lowered = response.message.lower()
    assert "digital growth & technology management partner" in lowered
    assert "smbs" in lowered
    assert "kolkata, india" in lowered
    assert "us and europe" in lowered
    assert "hand in hand" in lowered
    assert response.suggestions == []


@pytest.mark.asyncio
async def test_service_list_returns_full_approved_lineup_with_links(patched_orchestrator):
    orch, _ = patched_orchestrator
    response = await orch.process_message(
        ChatRequest(session_id="s1", message="What services do you offer?")
    )
    for name in OFFICIAL_SERVICE_NAMES:
        assert name in response.message, name
    assert "152 service lines" not in response.message
    assert "web-design-and-development" in response.message
    assert "ai-agents-and-automation" in response.message
    assert "lead-generation-and-performance-marketing" in response.message
    assert "social-media-marketing-management" in response.message
    assert "Book a call" not in response.message
    assert response.suggestions == []
    assert response.show_booking is False


@pytest.mark.asyncio
async def test_us_smb_question_is_answered_directly(patched_orchestrator):
    orch, _ = patched_orchestrator
    response = await orch.process_message(
        ChatRequest(session_id="s1", message="Do you work with US SMBs?")
    )
    lowered = response.message.lower()
    assert lowered.startswith("yes")
    assert "small and mid-sized businesses" in lowered
    assert "us and europe" in lowered
    assert "kolkata, india" in lowered
    assert "what kind of business" not in lowered
    assert response.suggestions == []


def test_typo_and_natural_variants_route_to_company_knowledge():
    for question in (
        "what services do u offer",
        "where r u located",
        "do u work with us smbs",
        "What projects have you done?",
        "Can you show me your work?",
        "Do you have case studies?",
        "Do you have testimonials?",
    ):
        assert ChatOrchestrator._looks_like_company_knowledge_question(question), question
    assert ChatOrchestrator._looks_like_work_request("What projects have you done?")
    assert not ChatOrchestrator._looks_like_work_request(
        "Do you write blogs for clients?"
    )


@pytest.mark.asyncio
async def test_proof_retrieval_formats_clean_unique_results_and_reports_missing_testimonial(
    monkeypatch,
):
    rag_mod._REPLY_CACHE.clear()
    listing = {
        "text": "Browse Our Resources\n(Source: https://www.abacusdigital.net/blog)\n\nLatest Stories Blogs",
        "score": 0.99,
        "metadata": {
            "source_url": "https://www.abacusdigital.net/blog",
            "title": "Browse Our Resources",
            "section": "blog",
        },
    }
    case_chunk = {
        "text": (
            "Case Study: How We Cut Downtime\n"
            "(Source: https://www.abacusdigital.net/blog/case-study-iot)\n\n"
            "See how a flow sensor OEM cut downtime by 30% with IoT-driven "
            "predictive maintenance. More details follow."
        ),
        "score": 0.80,
        "metadata": {
            "source_url": "https://www.abacusdigital.net/blog/case-study-iot/",
            "title": "Case Study: How We Cut Downtime",
            "section": "blog",
        },
    }
    duplicate_case = {
        **case_chunk,
        "score": 0.70,
        "metadata": {
            **case_chunk["metadata"],
            "source_url": "https://www.abacusdigital.net/blog/case-study-iot",
        },
    }

    async def fake_search(**kwargs):
        return [listing, case_chunk, duplicate_case]

    monkeypatch.setattr(rag_mod.vector_store, "search", fake_search)
    result = await rag_mod.rag_engine.answer("Do you have testimonials?")

    answer = result["answer"]
    assert result["grounded"] is True
    assert result["model_used"] == "work_proof"
    assert result["source_link"] is None
    assert "don't have a published client testimonial" in answer.lower()
    assert "Case Study: How We Cut Downtime" in answer
    assert answer.count("case-study-iot") == 1
    assert "(Source:" not in answer
    assert "Browse Our Resources" not in answer
    assert "Latest Stories" not in answer
    assert "..." not in answer
    assert "book a discovery call" not in answer.lower()


@pytest.mark.asyncio
async def test_proof_retrieval_without_results_is_honest_and_has_no_cta(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(
        rag_mod.vector_store, "search", AsyncMock(return_value=[])
    )
    result = await rag_mod.rag_engine.answer("Do you have case studies?")
    lowered = result["answer"].lower()
    assert "don't have a published case study" in lowered
    assert "book a discovery call" not in lowered
    assert "what kind of business" not in lowered


@pytest.mark.asyncio
async def test_work_request_routes_to_proof_without_email_or_booking_cta(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    monkeypatch.setattr(
        co_mod.intent_classifier,
        "classify",
        AsyncMock(return_value={"intent": Intent.PROJECT_INTAKE, "confidence": 0.9, "details": ""}),
    )
    monkeypatch.setattr(
        co_mod.rag_engine,
        "answer",
        AsyncMock(return_value={
            "answer": "Here's some genuine published work from our site:\n\n- [Case Study](https://www.abacusdigital.net/blog/case-study-iot) — A published case study.",
            "sources": [],
            "source_link": None,
            "model_used": "work_proof",
            "cost": 0.0,
            "grounded": True,
        }),
    )
    response = await orch.process_message(
        ChatRequest(session_id="s1", message="Can you show me your work?")
    )
    assert "Case Study" in response.message
    assert response.intent == "question"
    assert response.suggestions == []
    assert response.show_booking is False
    assert "book a discovery call" not in response.message.lower()


@pytest.mark.asyncio
async def test_followup_history_enriches_retrieval_and_is_not_duplicated(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    search_queries = []

    async def fake_search(**kwargs):
        search_queries.append(kwargs["query"])
        return [{
            "text": "Our Cybersecurity service covers audits and hardening.",
            "score": 0.85,
            "metadata": {"source": "service_cybersecurity", "service": "Cybersecurity"},
        }]

    monkeypatch.setattr(rag_mod.vector_store, "search", fake_search)
    generate = AsyncMock(return_value={
        "content": "It covers security audits, hardening, and ongoing monitoring.",
        "model_used": "m1",
        "cost": 0.001,
    })
    monkeypatch.setattr(rag_mod.llm_router, "generate", generate)
    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=AsyncMock(return_value={
            "status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0,
        }),
        validate_relevance=AsyncMock(return_value={
            "relevance": "specific", "checked": True, "confidence": 0.9, "cost": 0.0,
        }),
    ))

    history = [
        {"role": "user", "content": "Tell me about your cybersecurity service"},
        {"role": "assistant", "content": "We offer Cybersecurity for SMBs."},
        {"role": "user", "content": "How does that work?"},
    ]
    result = await rag_mod.rag_engine.answer(
        "How does that work?", conversation_history=history
    )
    assert result["grounded"] is True
    assert "cybersecurity" in search_queries[0].lower()
    sent_messages = generate.await_args.kwargs["messages"]
    assert sum(
        1 for m in sent_messages
        if m["role"] == "user" and m["content"] == "How does that work?"
    ) == 1


def test_static_company_overview_contains_approved_facts_and_all_services():
    chunks = get_knowledge_chunks()
    overview = next(c["text"] for c in chunks if c["id"] == "company_overview")
    assert "Headquarters: Kolkata, India" in overview
    assert "Client Markets: the US and Europe" in overview
    for name in OFFICIAL_SERVICE_NAMES:
        assert name in overview, name


def test_crawler_indexes_proof_pages_and_skips_listing_indexes():
    crawler = SiteCrawler("https://www.abacusdigital.net")
    assert crawler._is_indexable("https://www.abacusdigital.net/blog/case-study-iot")
    assert crawler._is_indexable("https://www.abacusdigital.net/testimonials")
    assert crawler._is_indexable("https://www.abacusdigital.net/work/acme")
    assert crawler._is_indexable("https://www.abacusdigital.net/resources/whitepaper")
    assert not crawler._is_indexable("https://www.abacusdigital.net/blog")
    assert not crawler._is_indexable("https://www.abacusdigital.net/resources")
    assert not crawler._is_indexable("https://www.abacusdigital.net/client/portal")
