"""Focused regressions for general conversational quality behavior.

These cover routing, grounding, clean proof formatting, typo handling, and
history isolation without live model or database calls.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import chat_orchestrator as co_mod
from app import rag_engine as rag_mod
from app.chat_orchestrator import ChatOrchestrator
from app.company_profile import (
    is_company_information_question,
    is_location_question,
    is_service_list_question,
    normalize_company_text,
)
from app.config import SYSTEM_PROMPT_BASE
from app.guardrails import ContentGuardrails
from app.models import ChatRequest, ConversationState, Intent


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
    orch._maybe_notify_new_lead = AsyncMock(return_value=None)
    state = ConversationState(session_id="s1", consent_shown=True, consent_given=True)
    orch._sessions["s1"] = state
    return orch, fake_db


def _rag_ok(answer, sources=None, model_used="m1"):
    return {
        "answer": answer,
        "sources": sources or [],
        "source_link": None,
        "model_used": model_used,
        "cost": 0.0,
        "grounded": True,
        "validation_status": "supported",
        "validation_confidence": 0.9,
        "validation_cost": 0.0,
    }


def test_location_answer_is_concise_and_does_not_repeat_positioning():
    from app.company_profile import company_location_answer

    answer = company_location_answer()
    assert "Kolkata, India" in answer
    assert "Digital Growth & Technology Management" not in answer


@pytest.mark.asyncio
async def test_location_question_returns_only_location(patched_orchestrator):
    orch, _ = patched_orchestrator
    resp = await orch.process_message(
        ChatRequest(session_id="s1", message="Where is this company located?")
    )
    lowered = resp.message.lower()
    assert "we're based in kolkata, india" in lowered
    assert "digital growth & technology management" not in lowered
    assert resp.suggestions == []


@pytest.mark.asyncio
async def test_multipart_company_question_uses_grounded_path_not_location_shortcut(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    classify = AsyncMock(return_value={
        "intent": Intent.QUALIFICATION, "confidence": 0.9, "details": "",
    })
    monkeypatch.setattr(co_mod.intent_classifier, "classify", classify)
    intake_turn = AsyncMock(side_effect=AssertionError("intake must not run"))
    monkeypatch.setattr(co_mod.intake_agent, "run_turn", intake_turn)
    rag = AsyncMock(return_value=_rag_ok(
        "Yes, we are an established company. We were founded in 2001 and "
        "have been operating since then. Our team is based in Kolkata, India."
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(answer=rag))

    resp = await orch.process_message(ChatRequest(
        session_id="s1",
        message=(
            "Are you an established company? How long have you been operating, "
            "and where is your team based?"
        ),
    ))
    rag.assert_awaited_once()
    assert "2001" in resp.message
    assert "kolkata" in resp.message.lower()
    assert "established" in resp.message.lower()
    assert intake_turn.call_count == 0


@pytest.mark.asyncio
async def test_multipart_company_question_has_approved_profile_evidence_without_retrieval(
    monkeypatch,
):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[]))
    generate = AsyncMock(return_value={
        "content": (
            "Yes, we are an established company founded in 2001. Our team is "
            "based in Kolkata, India."
        ),
        "model_used": "m1",
        "cost": 0.0,
    })
    monkeypatch.setattr(rag_mod.llm_router, "generate", generate)
    captured = {}

    async def validate(**kwargs):
        captured["evidence"] = kwargs["evidence"]
        return {"status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0}

    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=validate,
        validate_relevance=AsyncMock(return_value={
            "relevance": "specific", "checked": True, "confidence": 0.9, "cost": 0.0,
        }),
    ))

    result = await rag_mod.rag_engine.answer(
        "Are you an established company? How long have you been operating, "
        "and where is your team based?"
    )
    assert result["grounded"] is True
    assert "2001" in result["answer"]
    assert "Kolkata" in result["answer"]
    evidence = captured["evidence"]
    assert any(
        "APPROVED COMPANY PROFILE FACTS" in (item.get("text") or "")
        for item in evidence
    )


@pytest.mark.asyncio
async def test_manufacturing_experience_question_is_informational_and_grounded(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    assert is_company_information_question(
        "Have you actually worked with manufacturing companies in the US or Europe before?"
    )
    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUALIFICATION, "confidence": 0.9, "details": ""}
    ))
    intake_turn = AsyncMock(side_effect=AssertionError("intake must not run"))
    monkeypatch.setattr(co_mod.intake_agent, "run_turn", intake_turn)
    rag = AsyncMock(return_value=_rag_ok(
        "We work with SMBs in the US and Europe and focus on manufacturing, "
        "but I don't have confirmed details on specific past manufacturing "
        "clients. Our team can confirm that."
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(answer=rag))

    resp = await orch.process_message(ChatRequest(
        session_id="s1",
        message=(
            "Have you actually worked with manufacturing companies in the US "
            "or Europe before?"
        ),
    ))
    rag.assert_awaited_once()
    assert resp.intent == "question"
    assert "confirmed details" in resp.message.lower()
    assert intake_turn.call_count == 0
    assert "proven past experience" in rag_mod._RAG_SECTION_GROUNDING


@pytest.mark.asyncio
async def test_project_proof_dedupes_titles_labels_case_studies_and_cleans_fragments(
    monkeypatch,
):
    rag_mod._REPLY_CACHE.clear()
    chunks = [
        {
            "text": "Browse Our Resources\n(Source: https://www.abacusdigital.net/blog)\n\nLatest Stories Blogs",
            "score": 0.99,
            "metadata": {
                "source_url": "https://www.abacusdigital.net/blog",
                "title": "Browse Our Resources",
                "section": "blog",
            },
        },
        {
            "text": (
                "Case Study: How We Cut Downtime\n"
                "(Source: https://www.abacusdigital.net/blog/case-study-iot)\n\n"
                "Skip to content Menu. See how a flow sensor OEM cut downtime "
                "by 30% with IoT-driven predictive maintenance."
            ),
            "score": 0.86,
            "metadata": {
                "source_url": "https://www.abacusdigital.net/blog/case-study-iot",
                "title": "Case Study: How We Cut Downtime",
                "section": "blog",
            },
        },
        {
            "text": "Duplicate copy of the same case study.",
            "score": 0.82,
            "metadata": {
                "source_url": "https://www.abacusdigital.net/work/iot-case-study",
                "title": "Case Study: How We Cut Downtime",
                "section": "work",
            },
        },
        {
            "text": (
                "SEO Tips for Manufacturing Teams\n"
                "(Source: https://www.abacusdigital.net/blog/seo-tips)\n\n"
                "Skip to content. Menu. Search. This article explains how "
                "manufacturing teams can improve organic visibility."
            ),
            "score": 0.80,
            "metadata": {
                "source_url": "https://www.abacusdigital.net/blog/seo-tips",
                "title": "SEO Tips for Manufacturing Teams",
                "section": "blog",
            },
        },
    ]
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=chunks))

    result = await rag_mod.rag_engine.answer(
        "Can I see some projects you've completed for other businesses?"
    )
    answer = result["answer"]
    assert result["model_used"] == "work_proof"
    assert answer.count("Case Study: How We Cut Downtime") == 1
    assert "Case study" in answer
    assert "Blog article" in answer
    assert "Case studies are listed separately from general blog articles" in answer
    assert "SEO Tips for Manufacturing Teams" in answer
    assert "(Source:" not in answer
    assert "Skip to content" not in answer
    assert "Browse Our Resources" not in answer
    assert "https://www.abacusdigital.net/blog/case-study-iot" in answer
    assert "https://www.abacusdigital.net/blog/seo-tips" in answer


@pytest.mark.asyncio
async def test_ohio_how_we_work_question_skips_identity_intake_and_email_capture(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    state = orch._sessions["s1"]
    state.intake_data = {"name": "Alex", "company": "Ohio Co", "business_type": "Manufacturing"}
    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.PROJECT_INTAKE, "confidence": 0.9, "details": ""}
    ))
    intake_turn = AsyncMock(side_effect=AssertionError("intake must not run"))
    monkeypatch.setattr(co_mod.intake_agent, "run_turn", intake_turn)
    rag = AsyncMock(return_value=_rag_ok(
        "We usually start with a short scoping conversation, then agree on "
        "milestones. I don't have confirmed details on dedicated points of "
        "contact, so our team can confirm that for you."
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(answer=rag))

    resp = await orch.process_message(ChatRequest(
        session_id="s1",
        message=(
            "We're based in Ohio. How would working with a company like yours "
            "actually work? Would we have a dedicated point of contact?"
        ),
    ))
    rag.assert_awaited_once()
    assert intake_turn.call_count == 0
    assert resp.intent == "question"
    assert state.email_capture_pending is False
    assert "best email" not in resp.message.lower()
    assert "what kind of business" not in resp.message.lower()


@pytest.mark.asyncio
async def test_casual_question_gets_natural_reply_without_sales_hijack(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    state = orch._sessions["s1"]
    state.in_intake = True
    state.intake_data = {"name": "Alex", "company": "Ohio Co", "business_type": "Manufacturing"}
    state.messages = [
        {"role": "user", "content": "We need a new website for our factory."},
        {"role": "assistant", "content": "What outcome matters most for the new site?"},
    ]
    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.GENERAL, "confidence": 0.9, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(side_effect=AssertionError("casual question should not retrieve"))
    ))
    gen = AsyncMock(return_value={
        "content": "No, I'm Abby, the AI assistant for Abacus Digital. Not a chicken.",
        "model_used": "m1",
        "cost": 0.0,
    })
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=True, generate=gen))

    resp = await orch.process_message(
        ChatRequest(session_id="s1", message="Are you a chicken?")
    )
    assert "Abby" in resp.message
    assert "AI assistant" in resp.message
    assert "chicken" in resp.message.lower()
    assert "what kind of business" not in resp.message.lower()
    assert "email" not in resp.message.lower()
    assert state.email_capture_pending is False
    sent_messages = gen.await_args.kwargs["messages"]
    assert not any(
        "factory" in (m.get("content") or "") or "new website" in (m.get("content") or "")
        for m in sent_messages
    )


@pytest.mark.asyncio
async def test_unknown_support_question_is_honest_and_has_no_discovery_pitch(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    state = orch._sessions["s1"]
    state.intake_data = {"name": "Alex", "company": "Ohio Co", "business_type": "Manufacturing"}
    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUALIFICATION, "confidence": 0.9, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(return_value=rag_mod.RAGEngine._no_answer_result())
    ))
    intake_turn = AsyncMock(side_effect=AssertionError("intake must not run"))
    monkeypatch.setattr(co_mod.intake_agent, "run_turn", intake_turn)

    resp = await orch.process_message(ChatRequest(
        session_id="s1",
        message=(
            "What happens after a project is completed? Do you provide ongoing "
            "support if something stops working?"
        ),
    ))
    lowered = resp.message.lower()
    assert "verified answer" in lowered
    assert "contact" in lowered
    assert "book a call" not in lowered
    assert "discovery call" not in lowered
    assert "what kind of business" not in lowered
    assert state.email_capture_pending is False
    assert intake_turn.call_count == 0


@pytest.mark.asyncio
async def test_delivery_question_is_informational_and_prompt_forbids_invented_guarantees(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    rag = AsyncMock(return_value=_rag_ok(
        "We plan milestones during scoping. I don't have confirmed details on "
        "guaranteed delivery dates, so our team can confirm that."
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(answer=rag))
    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.GENERAL, "confidence": 0.9, "details": ""}
    ))

    resp = await orch.process_message(ChatRequest(
        session_id="s1",
        message=(
            "How do you make sure projects are delivered on time? What happens "
            "if things don't go according to plan?"
        ),
    ))
    rag.assert_awaited_once()
    assert resp.intent == "question"
    assert "formal engagement process" not in resp.message.lower()
    assert "Never promise on-time delivery" in rag_mod._RAG_SECTION_GROUNDING


@pytest.mark.asyncio
async def test_why_choose_returns_value_prop_without_discovery_or_booking(patched_orchestrator):
    orch, _ = patched_orchestrator
    resp = await orch.process_message(ChatRequest(
        session_id="s1", message="Why should I choose Abacus Digital?"
    ))
    lowered = resp.message.lower()
    assert "2001" in lowered
    assert "engineering" in lowered
    assert "one partner" in lowered
    assert "what outcome" not in lowered
    assert "what kind of business" not in lowered
    assert "book a call" not in lowered
    assert "discovery call" not in lowered
    assert resp.suggestions == []


@pytest.mark.asyncio
async def test_casual_question_classified_as_question_stays_conversational(
    patched_orchestrator, monkeypatch
):
    orch, _ = patched_orchestrator
    state = orch._sessions["s1"]
    state.in_intake = True
    monkeypatch.setattr(co_mod.intent_classifier, "classify", AsyncMock(
        return_value={"intent": Intent.QUESTION, "confidence": 0.9, "details": ""}
    ))
    monkeypatch.setattr(co_mod, "rag_engine", SimpleNamespace(
        answer=AsyncMock(side_effect=AssertionError("casual question should not retrieve"))
    ))
    intake_turn = AsyncMock(side_effect=AssertionError("intake must not run"))
    monkeypatch.setattr(co_mod.intake_agent, "run_turn", intake_turn)
    gen = AsyncMock(return_value={
        "content": "No, I'm Abby, the AI assistant for Abacus Digital. Not a chicken.",
        "model_used": "m1",
        "cost": 0.0,
    })
    monkeypatch.setattr(co_mod, "llm_router", SimpleNamespace(configured=True, generate=gen))

    resp = await orch.process_message(
        ChatRequest(session_id="s1", message="Are you a chicken?")
    )
    lowered = resp.message.lower()
    assert "abby" in lowered
    assert "chicken" in lowered
    assert "book a call" not in lowered
    assert "contact" not in lowered
    assert "discovery" not in lowered
    assert resp.suggestions == []
    instruction = gen.await_args.kwargs["messages"][0]["content"].lower()
    assert "do not" in instruction and "booking" in instruction
    assert intake_turn.call_count == 0


@pytest.mark.asyncio
async def test_manufacturing_experience_has_grounded_profile_evidence(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[]))
    generate = AsyncMock(return_value={
        "content": (
            "We support manufacturing work through Engineering Services, "
            "including reverse engineering, 3D modeling, mechanical design, "
            "and civil design. We serve SMBs in the US and Europe, but I don't "
            "have confirmed details on specific past manufacturing client "
            "projects."
        ),
        "model_used": "m1",
        "cost": 0.0,
    })
    monkeypatch.setattr(rag_mod.llm_router, "generate", generate)
    captured = {}

    async def validate(**kwargs):
        captured["evidence"] = kwargs["evidence"]
        return {"status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0}

    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=validate,
        validate_relevance=AsyncMock(return_value={
            "relevance": "specific", "checked": True, "confidence": 0.9, "cost": 0.0,
        }),
    ))

    result = await rag_mod.rag_engine.answer(
        "Do you have manufacturing experience?"
    )
    assert result["grounded"] is True
    assert "engineering services" in result["answer"].lower()
    assert any(
        "Manufacturing:" in (item.get("text") or "")
        for item in captured["evidence"]
    )


def test_typos_and_natural_variants_route_to_company_handlers():
    assert is_location_question("where is this compny locted")
    assert is_service_list_question("wat servises do u ofer")
    assert normalize_company_text("where is this compny locted") == "where is this company located"


def test_reply_prompt_does_not_force_sales_tail_or_quick_call_pitch():
    assert "A one-sentence answer is complete" in SYSTEM_PROMPT_BASE
    assert "Never answer with just a fact and stop" not in SYSTEM_PROMPT_BASE
    assert "quick call" not in SYSTEM_PROMPT_BASE.lower()
    assert "do not turn that gap into a sales pitch" in SYSTEM_PROMPT_BASE.lower()


def test_commitment_guardrail_does_not_flag_honest_negation():
    response = "We don't guarantee fixed delivery dates, but we agree milestones together."
    assert ContentGuardrails.check_commitment_language(response) == response


def test_standalone_question_is_not_enriched_with_prior_topic():
    history = [
        {"role": "user", "content": "We need a new website for our factory."},
        {"role": "assistant", "content": "What outcome matters most?"},
    ]
    assert rag_mod.RAGEngine._build_retrieval_query("Are you a chicken?", history) == "Are you a chicken?"
    assert "new website" in rag_mod.RAGEngine._build_retrieval_query(
        "How does that work?", history
    )


@pytest.mark.asyncio
async def test_rag_omits_conversation_history_for_unrelated_later_question(monkeypatch):
    rag_mod._REPLY_CACHE.clear()
    monkeypatch.setattr(rag_mod.vector_store, "search", AsyncMock(return_value=[{
        "text": "Our refund policy is handled by the team on a case-by-case basis.",
        "score": 0.9,
        "metadata": {"source": "policy", "title": "Policy"},
    }]))
    captured_messages = {}

    async def fake_generate(**kwargs):
        captured_messages["messages"] = kwargs["messages"]
        return {
            "content": "Refund requests are reviewed by our team case by case.",
            "model_used": "m1",
            "cost": 0.0,
        }

    monkeypatch.setattr(rag_mod.llm_router, "generate", fake_generate)
    monkeypatch.setattr(rag_mod, "evidence_validator", SimpleNamespace(
        validate=AsyncMock(return_value={
            "status": "supported", "confidence": 0.9, "safe_answer": "", "cost": 0.0,
        }),
        validate_relevance=AsyncMock(return_value={
            "relevance": "specific", "checked": True, "confidence": 0.9, "cost": 0.0,
        }),
    ))
    history = [
        {"role": "user", "content": "We need a new website for our factory."},
        {"role": "assistant", "content": "What outcome matters most?"},
    ]
    result = await rag_mod.rag_engine.answer(
        "What is your refund policy?", conversation_history=history
    )
    assert result["grounded"] is True
    sent = captured_messages["messages"]
    user_messages = [m for m in sent if m["role"] == "user"]
    assert len(user_messages) == 1
    assert user_messages[0]["content"] == "What is your refund policy?"
    assert "factory" not in sent[0]["content"]


def test_differentiation_questions_match_and_do_not_route_to_working_process():
    from app.company_profile import is_company_differentiation_question, policy_answer

    for question in (
        "What makes Abacus different?",
        "Why should I choose Abacus Digital?",
        "Why we should choose Abacus",
        "What sets you apart?",
    ):
        assert is_company_differentiation_question(question)
        assert policy_answer(question) is None

    assert not is_company_differentiation_question(
        "How would working with Abacus actually work?"
    )
    assert policy_answer("How would working with Abacus actually work?") is not None


def test_company_identity_accepts_brief_information_paraphrase():
    from app.company_profile import is_company_identity_question

    assert is_company_identity_question("Provide brief information about Abacus")
    assert is_company_identity_question("Give me a brief overview about Abacus")
