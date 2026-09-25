"""Phase 4.5 regression tests for active-problem-local next-question routing."""

from types import SimpleNamespace

from app.problem_state import ProblemStateEngine


def make_state(*messages):
    return SimpleNamespace(
        messages=[{"role": "user", "content": content} for content in messages],
        qualification_data={},
        intake_data={},
    )


def test_website_resume_uses_active_problem_local_unresolved_target():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "Our website gets visitors but very few people contact us.",
            "There isn't a clear call to action.",
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
            "Going back to the website, there's no clear contact path.",
        )
    )

    assert state.active_problem == "conversion"
    conversion = state.problems["conversion"]
    assert conversion.facts.get("conversion_mechanism")
    assert conversion.unknowns == ["current_state"]
    assert engine.next_question(state) == engine.QUESTION_CATALOG["current_state"]


def test_ai_problem_is_complete_for_state_layer_after_audience_and_process():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state(
            "Actually, I want to use AI to improve customer support.",
            "Customers should be able to ask questions and get help.",
        )
    )

    assert state.active_problem == "ai"
    assert state.problems["ai"].unknowns == []
    assert engine.next_question(state) is None


def test_ambiguous_website_need_still_uses_local_discriminator():
    engine = ProblemStateEngine()
    state = engine.initialize_from_existing_state(
        make_state("I don't have enough customers online.")
    )

    assert state.active_problem in {"website_traffic", "conversion"}
    assert engine.next_question(state) == engine.QUESTION_CATALOG["traffic_vs_conversion"]
