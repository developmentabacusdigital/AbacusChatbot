"""
Phase 4 regression tests: AI evidence extraction and active-problem question ownership.

These tests protect the live Phase 4 behavior:
1. "I don't have enough customers online" must ask the traffic-vs-conversion
   discriminator rather than generic current-state discovery.
2. "customer support" establishes a customer-facing AI audience.
3. "Customers should be able to ask questions and get help" establishes the
   AI process and must not cause the audience question to repeat.
4. Website and AI problem-local state remain isolated.
"""

from app.problem_state import ProblemStateEngine


def make_state(messages):
    class State:
        qualification_data = {}
        intake_data = {}

        def __init__(self):
            self.messages = [
                {"role": "user", "content": message}
                for message in messages
            ]

    return State()


def test_ambiguous_online_customers_still_asks_traffic_vs_conversion():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(["I don't have enough customers online"])
    )

    assert state.known_facts.get("website_traffic") == "insufficient"
    assert "traffic_vs_conversion" not in state.known_facts
    assert engine.next_question(state) == engine.QUESTION_CATALOG["traffic_vs_conversion"]


def test_customer_support_sets_ai_audience_to_customers():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(["Actually, I want to use AI to improve customer support."])
    )

    assert state.known_facts.get("ai_interest") is True
    assert state.known_facts.get("ai_audience") == "customers"


def test_customer_questions_and_help_sets_ai_process_without_reasking_audience():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state([
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        ])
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
        make_state([
            "I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        ])
    )

    assert "website_traffic" not in state.problems
    assert "conversion" not in state.problems
    assert "website" not in state.problems


def test_website_and_ai_local_state_remain_separate():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state([
            "Our website gets visitors but very few people contact us.",
            "They usually leave because there is no clear call to action.",
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        ])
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
