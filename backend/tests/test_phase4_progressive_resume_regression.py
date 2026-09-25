from app.problem_state import ProblemStateEngine
from app.progressive_decision_engine import ProgressiveDecisionEngine


def test_website_to_ai_to_website_resumes_with_current_state():
    state_engine = ProblemStateEngine()
    progressive_engine = ProgressiveDecisionEngine()

    messages = [
        "Our website gets visitors but very few people contact us.",
        "They usually leave because there is no clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ]

    state = None

    for message in messages:
        if state is None:
            state = state_engine.initialize_from_existing_state(
                state=None,
                message=message,
            )
        else:
            state = state_engine.update_from_message(
                state,
                message,
            )

    assert state.active_problem == "conversion"

    conversion = state.problems["conversion"]

    assert conversion.facts["traffic_vs_conversion"] == "conversion"
    assert conversion.facts["conversion_mechanism"]
    assert "current_state" in conversion.unknowns

    decision = progressive_engine.evaluate(state)

    assert decision.action == "ask"
    assert decision.target == "current_state"
    assert decision.question == (
        "What do you have in place today, and what part of the "
        "current setup is causing the most friction?"
    )


def test_progressive_engine_does_not_crash_when_website_context_is_active():
    state_engine = ProblemStateEngine()
    progressive_engine = ProgressiveDecisionEngine()

    state = state_engine.initialize_from_existing_state(
        state=None,
        message="Our website gets visitors but very few people contact us.",
    )

    state = state_engine.update_from_message(
        state,
        "There is no clear call to action.",
    )

    decision = progressive_engine.evaluate(state)

    assert decision.action == "ask"
    assert decision.target == "current_state"
