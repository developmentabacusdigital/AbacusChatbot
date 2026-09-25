from types import SimpleNamespace

from app.problem_state import ProblemStateEngine
from app.progressive_decision_engine import ProgressiveDecisionEngine


def make_state(*messages):
    return SimpleNamespace(
        messages=[{"role": "user", "content": m} for m in messages],
        qualification_data={},
        intake_data={},
    )


def test_customer_questions_and_help_is_ai_process():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        )
    )

    assert state.active_problem == "ai"
    assert state.known_facts.get("ai_audience") == "customers"
    assert state.known_facts.get("ai_process") == (
        "Customers should be able to ask questions and get help."
    )
    assert "ai_process" not in state.problems["ai"].unknowns


def test_ai_use_case_does_not_force_generic_success_question():
    state_engine = ProblemStateEngine()
    state = state_engine.initialize_from_existing_state(
        make_state(
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        )
    )

    decision = ProgressiveDecisionEngine().evaluate(state)

    assert decision.action == "diagnose"
    assert decision.hypothesis == "customer_ai_use_case"
    assert decision.evidence_needed == []
    assert decision.diagnosis


def test_full_context_switch_preserves_ai_use_case_and_website_resume():
    state_engine = ProblemStateEngine()
    state = state_engine.initialize_from_existing_state(
        make_state(
            "I don't have enough customers online.",
            "People visit the website, but very few contact us.",
            "There isn't a clear call to action.",
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
            "Going back to the website, there's no clear contact path.",
        )
    )

    assert state.active_problem == "conversion"
    assert state.problems["ai"].facts.get("ai_audience") == "customers"
    assert state.problems["ai"].facts.get("ai_process") == (
        "Customers should be able to ask questions and get help."
    )

    conversion = state.problems["conversion"]
    assert conversion.facts.get("conversion_mechanism")
    assert "current_state" in conversion.unknowns

    decision = ProgressiveDecisionEngine().evaluate(state)
    assert decision.action == "ask"
    assert decision.target == "current_state"
