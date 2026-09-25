from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

APP_DIR = Path(__file__).parents[1] / "app"
MODULE = APP_DIR / "evidence_tracker.py"
SOLVER_MODULE = APP_DIR / "progressive_solver.py"
PROBLEM_STATE_MODULE = APP_DIR / "problem_state.py"


def load_problem_state():
    spec = importlib.util.spec_from_file_location(
        "problem_state", PROBLEM_STATE_MODULE
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["problem_state"] = module
    spec.loader.exec_module(module)
    return module


def load_solver_module():
    load_problem_state()
    spec = importlib.util.spec_from_file_location(
        "progressive_solver", SOLVER_MODULE
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["progressive_solver"] = module
    spec.loader.exec_module(module)
    return module


def load_tracker_module():
    spec = importlib.util.spec_from_file_location(
        "evidence_tracker", MODULE
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["evidence_tracker"] = module
    spec.loader.exec_module(module)
    return module


def test_add_and_retrieve_evidence():
    tracker = load_tracker_module().EvidenceTracker()
    tracker.add("conversion_mechanism", "Visitors leave without contacting us.")
    assert tracker.has("conversion_mechanism")
    assert tracker.get("conversion_mechanism").value == (
        "Visitors leave without contacting us."
    )


def test_latest_evidence_replaces_previous_answer():
    tracker = load_tracker_module().EvidenceTracker()
    tracker.add("traffic_level", "Low traffic", confidence=0.7)
    tracker.add("traffic_level", "We get 5000 visitors monthly", confidence=0.9)

    record = tracker.get("traffic_level")
    assert record.value == "We get 5000 visitors monthly"
    assert record.confidence == 0.9


def test_missing_discriminators_are_explicit():
    tracker = load_tracker_module().EvidenceTracker()
    tracker.add("current_state", "Old website")

    assert tracker.missing(
        ["traffic_level", "conversion_mechanism", "current_state"]
    ) == ["traffic_level", "conversion_mechanism"]


def test_conversion_evidence_strengthens_conversion_hypothesis():
    solver = load_solver_module()
    tracker = load_tracker_module().EvidenceTracker()

    tracker.add(
        "conversion_mechanism",
        "We get many visitors but very few people contact us.",
    )

    hypotheses = solver.ProgressiveProblemSolver.HYPOTHESES["website_traffic"]
    scores = tracker.score_hypotheses(hypotheses)

    assert scores[0].hypothesis == "poor_conversion"
    assert scores[0].confidence > scores[1].confidence


def test_traffic_evidence_strengthens_traffic_hypothesis():
    solver = load_solver_module()
    tracker = load_tracker_module().EvidenceTracker()

    tracker.add(
        "traffic_level",
        "Traffic is low and we are not getting enough visitors.",
    )

    hypotheses = solver.ProgressiveProblemSolver.HYPOTHESES["website_traffic"]
    scores = tracker.score_hypotheses(hypotheses)

    assert scores[0].hypothesis == "insufficient_traffic"
    assert scores[0].confidence > scores[1].confidence


def test_contradicting_evidence_can_reverse_initial_hypothesis():
    solver = load_solver_module()
    tracker = load_tracker_module().EvidenceTracker()

    tracker.add(
        "traffic_level",
        "We actually get many visitors every month.",
    )
    tracker.add(
        "conversion_mechanism",
        "But almost nobody contacts us.",
    )

    hypotheses = solver.ProgressiveProblemSolver.HYPOTHESES["website_traffic"]
    scores = tracker.score_hypotheses(hypotheses)

    assert scores[0].hypothesis == "poor_conversion"
    assert "many visitors" in scores[1].contradicting_evidence


def test_strongest_hypothesis_returns_none_when_no_candidates_exist():
    tracker = load_tracker_module().EvidenceTracker()
    assert tracker.strongest_hypothesis([]) is None
