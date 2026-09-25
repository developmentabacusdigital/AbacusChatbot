"""
Phase 4 regression tests: AI evidence extraction, active-problem ownership,
and local-state resumption after an explicit context switch.

These tests import the repository's real ProblemStateEngine. They do not reference
assistant-side source files when copied into the repository.
"""

from types import SimpleNamespace

from app.problem_state import ProblemStateEngine


def make_state(*messages):
    return SimpleNamespace(
        messages=[{"role": "user", "content": content} for content in messages],
        qualification_data={},
        intake_data={},
    )


def build(*user_messages):
    engine = ProblemStateEngine()
    return engine.initialize_from_existing_state(make_state(*user_messages))


def test_ambiguous_online_customers_still_asks_traffic_vs_conversion():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state("I don't have enough customers online")
    )

    assert state.known_facts.get("website_traffic") == "insufficient"
    assert "traffic_vs_conversion" not in state.known_facts
    assert engine.next_question(state) == engine.QUESTION_CATALOG["traffic_vs_conversion"]


def test_customer_support_sets_ai_audience_to_customers():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state("Actually, I want to use AI to improve customer support.")
    )

    assert state.known_facts.get("ai_interest") is True
    assert state.known_facts.get("ai_audience") == "customers"


def test_customer_questions_and_help_sets_ai_process_without_reasking_audience():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        )
    )

    assert state.known_facts.get("ai_audience") == "customers"
    assert state.known_facts.get("ai_process") == (
        "Customers should be able to ask questions and get help."
    )

    ai_problem = state.problems["ai"]
    assert "ai_audience" not in ai_problem.unknowns
    assert "ai_process" not in ai_problem.unknowns
    assert engine.next_question(state) is None


def test_ai_evidence_does_not_create_website_problem_state():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        )
    )

    assert "website_traffic" not in state.problems
    assert "conversion" not in state.problems
    assert "website" not in state.problems


def test_website_and_ai_local_state_remain_separate():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "Our website gets visitors but very few people contact us.",
            "They usually leave because there is no clear call to action.",
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        )
    )

    website = state.problems["conversion"]
    ai = state.problems["ai"]

    assert website.facts.get("conversion") == "low"
    assert website.facts.get("conversion_mechanism")
    assert "ai_audience" not in website.facts
    assert "ai_process" not in website.facts

    assert ai.facts.get("ai_audience") == "customers"
    assert ai.facts.get("ai_process") == (
        "Customers should be able to ask questions and get help."
    )
    assert "conversion" not in ai.facts
    assert "conversion_mechanism" not in ai.facts


def test_returning_to_website_resumes_first_unresolved_local_target():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "Our website gets visitors but very few people contact us.",
            "They usually leave because there is no clear call to action.",
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
            "Going back to the website, there's no clear contact path.",
        )
    )

    assert state.active_problem == "conversion"

    website = state.problems["conversion"]
    assert website.facts.get("traffic_vs_conversion") == "conversion"
    assert website.facts.get("conversion_mechanism")
    assert "current_state" in website.unknowns
    assert "conversion_mechanism" not in website.unknowns

    assert engine.next_question(state) == engine.QUESTION_CATALOG["current_state"]
