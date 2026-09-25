"""Phase 4/5 control-plane regression tests.

These tests target the exact runtime handoff that previously allowed a context
return to resurrect an older discovery question. They intentionally avoid the
database and LLM layer: the bug is deterministic turn ownership and local
problem resumption.
"""

from backend.app.chat_orchestrator import ChatOrchestrator
from backend.app.models import ConversationState, Intent


def _state_with_transcript(messages):
    state = ConversationState(session_id="phase4-gojo-regression")
    state.messages = [{"role": "user", "content": message} for message in messages]
    state.message_count = len(state.messages)
    return state


def _resume_decision(messages):
    orchestrator = ChatOrchestrator()
    state = _state_with_transcript(messages)
    orchestrator._refresh_problem_state(state)

    decision = orchestrator._evaluate_progressive_decision(state)
    decision = orchestrator._resume_active_problem_after_explicit_switch(
        state,
        messages[-1],
        decision,
    )
    return orchestrator, state, decision


def test_explicit_return_to_website_resumes_current_state_not_conversion_mechanism():
    messages = [
        "Our website gets visitors but very few people contact us.",
        "They usually leave because there is no clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ]

    orchestrator, state, decision = _resume_decision(messages)

    assert state.problem_state["active_problem"] == "conversion"
    assert decision.action == "ask"
    assert decision.target == "current_state"
    assert decision.question == (
        "What do you have in place today, and what part of the current setup "
        "is causing the most friction?"
    )


def test_explicit_return_is_stronger_than_qualification_classifier_label():
    orchestrator = ChatOrchestrator()

    owner = orchestrator._decide_turn_owner(
        explicit_action="qualification",
        progressive_intent=True,
        progressive_action="ask",
        context_switch=True,
    )

    assert owner == orchestrator.TURN_PROGRESSIVE


def test_hard_explicit_action_still_wins_over_context_switch():
    orchestrator = ChatOrchestrator()

    for action in ("booking", "human_handoff", "data_deletion"):
        owner = orchestrator._decide_turn_owner(
            explicit_action=action,
            progressive_intent=True,
            progressive_action="ask",
            context_switch=True,
        )
        assert owner == orchestrator.TURN_EXPLICIT_ACTION


def test_final_response_application_uses_resumed_decision():
    messages = [
        "Our website gets visitors but very few people contact us.",
        "They usually leave because there is no clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ]

    orchestrator, state, decision = _resume_decision(messages)

    response = {
        "message": "stale handler response",
        "suggestions": ["stale"],
    }

    final_owner = orchestrator._final_progressive_response_owner(
        intent=Intent.PROJECT_INTAKE,
        final_explicit_action=None,
        progressive_decision=decision,
        state=state,
    )

    assert final_owner == orchestrator.TURN_PROGRESSIVE

    response = orchestrator._apply_progressive_decision_to_response(
        response,
        decision,
    )

    assert response["message"] == (
        "What do you have in place today, and what part of the current setup "
        "is causing the most friction?"
    )
    assert response["progressive_target"] == "current_state"
    assert response["progressive_action"] == "ask"


def test_ai_context_remains_local_when_returning_to_website():
    messages = [
        "Our website gets visitors but very few people contact us.",
        "They usually leave because there is no clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ]

    orchestrator, state, decision = _resume_decision(messages)
    problem_state = orchestrator.problem_state_engine.initialize_from_existing_state(state)

    conversion = problem_state.problems["conversion"]
    ai = problem_state.problems["ai"]

    assert problem_state.active_problem == "conversion"
    assert conversion.facts["conversion_mechanism"]
    assert conversion.facts.get("ai_process") is None
    assert ai.facts["ai_process"]
    assert decision.target == "current_state"


def test_service_question_does_not_count_as_problem_context_switch():
    orchestrator = ChatOrchestrator()

    assert not orchestrator._message_has_explicit_context_switch(
        "What services does Abacus Digital offer?"
    )


def test_normal_qualification_without_context_switch_keeps_qualification_owner():
    orchestrator = ChatOrchestrator()

    owner = orchestrator._decide_turn_owner(
        explicit_action="qualification",
        progressive_intent=False,
        progressive_action=None,
        context_switch=False,
    )

    assert owner == orchestrator.TURN_QUALIFICATION
