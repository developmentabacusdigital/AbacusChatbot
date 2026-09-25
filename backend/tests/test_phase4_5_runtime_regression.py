from app.problem_state import ProblemStateEngine
from app.progressive_decision_engine import ProgressiveDecisionEngine


def _build(messages):
    engine = ProblemStateEngine()
    state = None
    for message in messages:
        if state is None:
            state = engine.initialize_from_existing_state(state=None, message=message)
        else:
            state = engine.update_from_message(state, message)
    return state


def test_conversion_mechanism_survives_ai_context_switch():
    state = _build([
        "I don't have enough customers online.",
        "People visit the website, but very few contact us.",
        "There isn't a clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ])

    conversion = state.problems["conversion"]
    assert conversion.facts.get("conversion_mechanism") == (
        "There isn't a clear call to action."
    )


def test_ai_process_is_kept_in_ai_problem():
    state = _build([
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
    ])

    ai = state.problems["ai"]
    assert ai.facts.get("ai_process") == (
        "Customers should be able to ask questions and get help."
    )


def test_final_website_resume_asks_current_state():
    state = _build([
        "I don't have enough customers online.",
        "People visit the website, but very few contact us.",
        "There isn't a clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ])

    engine = ProgressiveDecisionEngine()
    decision = engine.evaluate(state)

    assert decision.action == "ask"
    assert decision.target == "current_state"
