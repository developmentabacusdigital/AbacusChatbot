import importlib.util
from pathlib import Path

MODULE = Path(__file__).parents[1] / "app" / "problem_state.py"
spec = importlib.util.spec_from_file_location("problem_state", MODULE)
problem_state = importlib.util.module_from_spec(spec)
spec.loader.exec_module(problem_state)


class FakeState:
    qualification_data = {}
    intake_data = {}
    problem_state = None


def build(messages):
    state = FakeState()
    state.messages = [{"role": "user", "content": m} for m in messages]
    return problem_state.ProblemStateEngine().initialize_from_existing_state(state)


def test_traffic_vs_conversion_question():
    ps = build(["I don't have enough customers online"])
    assert "website_traffic" in ps.problems
    assert problem_state.ProblemStateEngine().next_question(ps)


def test_conversion_problem_is_detected():
    ps = build(["Our website is old and few people contact us"])
    assert "conversion" in ps.problems
    assert "website" in ps.problems
    assert ps.diagnosis_confidence > 0


def test_multiple_problems_are_preserved():
    ps = build([
        "Our website is old, leads are poor, social media is unmanaged, and we want AI"
    ])
    assert "website" in ps.problems
    assert "conversion" in ps.problems
    assert "social_media" in ps.problems
    assert "ai" in ps.problems


def test_ai_audience_becomes_next_question():
    ps = build(["We want AI to help our business"])
    engine = problem_state.ProblemStateEngine()
    assert engine.next_question(ps) == engine.QUESTION_CATALOG["ai_audience"]


def test_limited_budget_is_constraint():
    ps = build(["We have a very limited budget and need quick results"])
    assert "budget_constraint" in ps.known_facts
    assert "Limited budget" in ps.constraints


def test_email_not_ready_on_first_vague_turn():
    ps = build(["I need help with my business"])
    assert problem_state.ProblemStateEngine().lead_capture_ready(ps) is False


def test_email_ready_after_meaningful_discovery():
    ps = build([
        "Our website is old and few people contact us",
        "We want more qualified leads"
    ])
    assert problem_state.ProblemStateEngine().lead_capture_ready(ps) is True


def test_ambiguous_online_customer_problem_does_not_resolve_traffic_split():
    ps = build(["I don't have enough customers online"])
    assert ps.known_facts.get("website_traffic") == "insufficient"
    assert "traffic_vs_conversion" not in ps.known_facts
    assert (
        problem_state.ProblemStateEngine().next_question(ps)
        == problem_state.ProblemStateEngine.QUESTION_CATALOG["traffic_vs_conversion"]
    )


def test_explicit_visitor_conversion_answer_resolves_traffic_split():
    ps = build([
        "I don't have enough customers online",
        "People visit the website, but very few actually contact us.",
    ])
    assert ps.known_facts.get("website_traffic") == "sufficient"
    assert ps.known_facts.get("conversion") == "low"
    assert ps.known_facts.get("traffic_vs_conversion") == "conversion"
    assert (
        problem_state.ProblemStateEngine().next_question(ps)
        == problem_state.ProblemStateEngine.QUESTION_CATALOG["conversion_mechanism"]
    )
