from pathlib import Path
import importlib.util
import sys


ROOT = Path(__file__).parents[1] / "app"


def load_module(name):
    path = ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare_dependencies():
    for name in [
        "problem_state",
        "progressive_solver",
        "evidence_tracker",
        "discriminator_selector",
        "diagnosis_stabilizer",
        "progressive_decision_engine",
    ]:
        if name not in sys.modules:
            load_module(name)


def make_state(**kwargs):
    problem_state = load_module("problem_state")

    values = {
        "active_problem": None,
        "problems": {},
        "known_facts": {},
        "unknowns": [],
        "constraints": [],
        "goals": [],
        "hypotheses": [],
        "diagnosis": None,
        "diagnosis_confidence": 0.0,
        "last_question": None,
        "questions_asked": [],
        "turn_count": 0,
    }

    values.update(kwargs)

    return problem_state.ProblemState(**values)


def get_engine():
    prepare_dependencies()
    module = sys.modules["progressive_decision_engine"]
    return module.ProgressiveDecisionEngine()


def test_traffic_problem_requests_discriminator():
    engine = get_engine()

    state = make_state(
        known_facts={
            "website_traffic": "We do not get enough customers online"
        }
    )

    decision = engine.evaluate(state)

    assert decision.action == "ask"
    assert decision.question
    assert decision.target


def test_conversion_evidence_drives_next_question():
    engine = get_engine()

    state = make_state(
        known_facts={
            "website_traffic": "We get many visitors",
            "conversion_mechanism": "People visit but very few contact us",
        }
    )

    decision = engine.evaluate(state)

    assert decision.action in {"ask", "diagnose"}
    assert decision.question or decision.diagnosis


def test_strong_conversion_signal_can_diagnose():
    engine = get_engine()

    state = make_state(
        known_facts={
            "website_traffic": "We get many visitors",
            "conversion_mechanism": (
                "People visit but almost nobody contacts us. "
                "The website gets traffic but produces very few enquiries."
            ),
        }
    )

    decision = engine.evaluate(state)

    assert decision.action in {"ask", "diagnose"}

    if decision.action == "diagnose":
        assert decision.diagnosis
        assert decision.confidence > 0


def test_ai_customer_and_internal_paths_remain_distinct():
    engine = get_engine()

    customer_state = make_state(
        known_facts={
            "ai_audience": "AI should interact with customers"
        }
    )

    internal_state = make_state(
        known_facts={
            "ai_audience": "AI should help our internal team"
        }
    )

    customer_decision = engine.evaluate(customer_state)

    engine = get_engine()

    internal_decision = engine.evaluate(internal_state)

    assert customer_decision.action in {"ask", "diagnose", "continue"}
    assert internal_decision.action in {"ask", "diagnose", "continue"}

    assert customer_decision.hypothesis != internal_decision.hypothesis


def test_unknown_problem_requests_clarification():
    engine = get_engine()

    state = make_state()

    decision = engine.evaluate(state)

    assert decision.action in {"clarify", "ask", "continue"}


def test_engine_remains_deterministic():
    state = make_state(
        known_facts={
            "website_traffic": "We get many visitors",
            "conversion_mechanism": "Very few visitors contact us",
        }
    )

    engine_one = get_engine()
    engine_two = get_engine()

    decision_one = engine_one.evaluate(state)
    decision_two = engine_two.evaluate(state)

    assert decision_one.action == decision_two.action
    assert decision_one.target == decision_two.target
    assert decision_one.question == decision_two.question
    assert decision_one.hypothesis == decision_two.hypothesis