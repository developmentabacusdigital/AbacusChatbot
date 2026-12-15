"""Focused regression tests for Phase 3 conversation-routing fixes."""

from app.chat_orchestrator import ChatOrchestrator


def test_tell_me_about_services_is_not_self_intro():
    assert ChatOrchestrator._looks_like_self_intro_request(
        "tell me about your services"
    ) is False


def test_tell_me_about_yourself_is_self_intro():
    assert ChatOrchestrator._looks_like_self_intro_request(
        "tell me about yourself"
    ) is True


def test_home_services_is_not_company_knowledge():
    assert ChatOrchestrator._looks_like_company_knowledge_question(
        "We provide home services"
    ) is False


def test_service_question_still_company_knowledge():
    assert ChatOrchestrator._looks_like_company_knowledge_question(
        "What services do you offer?"
    ) is True


def test_discovery_continuation_allows_short_genuine_answer():
    assert ChatOrchestrator._message_looks_like_discovery_continuation(
        "we need more leads"
    ) is True


def test_qualification_next_missing_field_skips_supplied():
    from app.lead_qualifier import lead_qualifier

    data = {
        "business_type": "clinic",
        "pain_point": "slow site",
        "budget_band": "5k_to_15k",
        "timeline": None,
        "decision_maker": None,
    }
    assert lead_qualifier.next_missing_field(data) == "timeline"
