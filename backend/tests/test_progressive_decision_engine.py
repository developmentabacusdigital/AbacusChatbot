from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1] / "app"


def load_module(name):
    path = ROOT / f"{name}.py"

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


def load_dependency(name):
    if name in sys.modules:
        return sys.modules[name]

    return load_module(name)


def prepare_dependencies():
    load_dependency("problem_state")
    load_dependency("progressive_solver")
    load_dependency("evidence_tracker")
    load_dependency("discriminator_selector")
    load_dependency("diagnosis_stabilizer")


def load_engine():
    prepare_dependencies()
    return load_module("progressive_decision_engine")


def make_state(**kwargs):
    problem_state_module = load_dependency("problem_state")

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

    return problem_state_module.ProblemState(**values)


def test_engine_can_be_created():
    module = load_engine()

    engine = module.ProgressiveDecisionEngine()

    assert engine is not None


def test_unknown_state_requests_clarification():
    module = load_engine()

    engine = module.ProgressiveDecisionEngine()

    state = make_state()

    decision = engine.evaluate(state)

    assert decision.action in {
        "clarify",
        "ask",
        "continue",
    }


def test_conversion_evidence_produces_progressive_decision():
    module = load_engine()

    engine = module.ProgressiveDecisionEngine()

    state = make_state(
        known_facts={
            "website_traffic": "We get many visitors",
            "conversion_mechanism":
                "People visit but very few contact us",
        }
    )

    decision = engine.evaluate(state)

    assert decision.action in {
        "ask",
        "diagnose",
        "continue",
    }

    assert decision.confidence >= 0.0


def test_engine_returns_structured_decision():
    module = load_engine()

    engine = module.ProgressiveDecisionEngine()

    state = make_state(
        known_facts={
            "website_traffic":
                "We get many visitors but few enquiries",
        }
    )

    decision = engine.evaluate(state)

    assert hasattr(decision, "action")
    assert hasattr(decision, "reason")
    assert hasattr(decision, "confidence")
    assert hasattr(decision, "evidence_needed")


def test_engine_does_not_call_an_llm():
    module = load_engine()

    engine = module.ProgressiveDecisionEngine()

    assert not hasattr(engine, "llm")
    assert not hasattr(engine, "llm_service")
