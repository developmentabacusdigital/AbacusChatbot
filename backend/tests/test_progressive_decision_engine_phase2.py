"""
Phase 2 tests for progressive_decision_engine.py.

These target the ProgressiveDecisionEngine directly, using its constructor's
existing dependency-injection points (solver=, evidence_tracker=,
discriminator_selector=, diagnosis_stabilizer=) to supply lightweight fakes
for the collaborators that live in sibling modules (progressive_solver.py,
evidence_tracker.py, discriminator_selector.py, diagnosis_stabilizer.py).
This lets the tests exercise the real gate / evidence-bridge logic added in
this change set without depending on those modules' internal behavior.

Run from the package directory containing progressive_decision_engine.py:

    pytest test_progressive_decision_engine.py -v
"""

from types import SimpleNamespace

import pytest

from app.progressive_decision_engine import ProgressiveDecisionEngine, ProgressiveDecision


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeEvidenceRecord:
    def __init__(self, value, source):
        self.value = value
        self.source = source


class FakeEvidenceTracker:
    """Mirrors the real EvidenceTracker's public surface used by the engine."""

    def __init__(self):
        self._evidence = {}

    def add(self, key, value, source="unknown"):
        self._evidence[key] = FakeEvidenceRecord(value, source)

    def score_hypotheses(self, hypotheses):
        return []


class FakeSelection:
    def __init__(self, target=None, question=None, reason=""):
        self.target = target
        self.question = question
        self.reason = reason


class FakeSelector:
    """Configurable stand-in for DiscriminatorSelector."""

    def __init__(self, target=None, question=None):
        self._target = target
        self._question = question

    def select(self, known_evidence=None, unresolved_hypotheses=None, preferred_targets=None):
        return FakeSelection(target=self._target, question=self._question, reason="fake selector")


class FakeSolverDecision:
    def __init__(self, action="continue", reason="", hypothesis=None, confidence=0.0, evidence_needed=None):
        self.action = action
        self.reason = reason
        self.hypothesis = hypothesis
        self.confidence = confidence
        self.evidence_needed = evidence_needed or []


class FakeCandidate:
    def __init__(self, key, required_evidence=()):
        self.key = key
        self.required_evidence = required_evidence


class FakeSolver:
    HYPOTHESES = {
        "website_traffic": (FakeCandidate("low_traffic_hypothesis", ("traffic_level",)),),
        "website": (FakeCandidate("conversion_hypothesis", ("conversion_mechanism",)),),
        "ai": (FakeCandidate("ai_hypothesis", ("ai_audience", "ai_process")),),
    }

    def analyze(self, state):
        return FakeSolverDecision()


class FakeDiagnosisResult:
    def __init__(self, status="continue", reason="", confidence=0.0, remaining_evidence=None, diagnosis=None):
        self.status = status
        self.reason = reason
        self.confidence = confidence
        self.remaining_evidence = remaining_evidence or []
        self.diagnosis = diagnosis


class FakeStabilizer:
    def __init__(self, status="continue"):
        self._status = status

    def evaluate(self, scores, required_evidence=None, known_evidence=None):
        return FakeDiagnosisResult(status=self._status)


def make_engine(selector_target=None, selector_question=None, stabilizer_status="continue"):
    return ProgressiveDecisionEngine(
        solver=FakeSolver(),
        evidence_tracker=FakeEvidenceTracker(),
        discriminator_selector=FakeSelector(target=selector_target, question=selector_question),
        diagnosis_stabilizer=FakeStabilizer(status=stabilizer_status),
    )


def problem_state(known_facts, active_problem=None, problems=None):
    return SimpleNamespace(
        known_facts=known_facts,
        active_problem=active_problem,
        problems=problems or {},
    )


# ---------------------------------------------------------------------------
# TEST 1
# ---------------------------------------------------------------------------

def test_first_website_message_asks_traffic_vs_conversion_not_conversion_mechanism():
    engine = make_engine(selector_target="conversion_mechanism", selector_question="wrong question")
    state = problem_state(
        known_facts={"website_traffic": None, "conversion": None},
        active_problem="not enough customers online",
    )

    decision = engine.evaluate(state)

    assert decision.action == "ask"
    assert decision.target == "traffic_vs_conversion"
    assert decision.target != "conversion_mechanism"
    assert decision.target != "ai_audience"


# ---------------------------------------------------------------------------
# TEST 2
# ---------------------------------------------------------------------------

def test_conversion_evidence_resolves_traffic_vs_conversion_and_advances():
    engine = make_engine(selector_target="conversion_mechanism", selector_question="where does it break down")
    state = problem_state(
        known_facts={"website_traffic": "sufficient", "conversion": "low"},
        active_problem="conversion problem",
    )

    decision = engine.evaluate(state)
    known_evidence = engine._known_evidence(state)

    assert known_evidence.get("traffic_vs_conversion") == "conversion"
    assert decision.action == "ask"
    assert decision.target != "traffic_vs_conversion"
    assert decision.target == "conversion_mechanism"


# ---------------------------------------------------------------------------
# TEST 3
# ---------------------------------------------------------------------------

def test_resolved_discriminator_does_not_repeat_on_re_evaluation():
    engine = make_engine(selector_target="conversion_mechanism", selector_question="q")
    state = problem_state(
        known_facts={"website_traffic": "sufficient", "conversion": "low"},
        active_problem="conversion problem",
    )

    first = engine.evaluate(state)
    second = engine.evaluate(state)

    assert first.target != "traffic_vs_conversion"
    assert second.target != "traffic_vs_conversion"


# ---------------------------------------------------------------------------
# TEST 6 / 7 / 10
# ---------------------------------------------------------------------------

def test_ai_hypothesis_does_not_hijack_unrelated_website_problem():
    # Selector is deliberately configured to prefer an AI target -- the gate
    # must win regardless, because traffic_vs_conversion is unresolved and
    # the active problem is a website problem with no AI signal at all.
    engine = make_engine(selector_target="ai_audience", selector_question="ai question")
    state = problem_state(
        known_facts={"website_traffic": None, "conversion": None},
        active_problem="not enough customers online",
    )

    decision = engine.evaluate(state)

    assert decision.target == "traffic_vs_conversion"
    assert decision.target != "ai_audience"


def test_ai_discovery_remains_available_when_actually_introduced():
    engine = make_engine(selector_target="ai_audience", selector_question="ai question")
    state = problem_state(
        known_facts={},
        active_problem="we want an AI chatbot to help customers",
    )

    decision = engine.evaluate(state)

    # No website-acquisition signal at all -- gate must not fire, selector's
    # AI target should be used untouched.
    assert decision.target == "ai_audience"


# ---------------------------------------------------------------------------
# Regression: website_traffic == "insufficient" alone must NOT resolve the discriminator
# ---------------------------------------------------------------------------

def test_ambiguous_insufficient_customers_does_not_resolve_to_traffic():
    engine = make_engine(
        selector_target="conversion_mechanism",
        selector_question="wrong question",
    )

    state = problem_state(
        known_facts={
            "website_traffic": "insufficient",
            "conversion": None,
        },
        active_problem="not enough customers online",
    )

    decision = engine.evaluate(state)

    assert decision.action == "ask"
    assert decision.target == "traffic_vs_conversion"

    known_evidence = engine._known_evidence(state)
    assert "traffic_vs_conversion" not in known_evidence

def test_explicit_low_traffic_remains_traffic_signal():
    engine = make_engine(
        selector_target="traffic_level",
        selector_question="How much traffic do you get?",
    )

    state = problem_state(
        known_facts={
            "website_traffic": "insufficient",
            "conversion": None,
        },
        active_problem="not enough website traffic",
    )

    engine.evaluate(state)

    known_evidence = engine._known_evidence(state)

    assert known_evidence.get("traffic_level") == "low traffic"
    assert "traffic_vs_conversion" not in known_evidence


# ---------------------------------------------------------------------------
# Regression test for the conversion_mechanism mis-bridging bug
# ---------------------------------------------------------------------------

def test_conversion_status_does_not_falsely_populate_conversion_mechanism():
    engine = make_engine(selector_target=None)
    state = problem_state(known_facts={"website_traffic": "sufficient", "conversion": "low"})

    engine.evaluate(state)
    known_evidence = engine._known_evidence(state)

    assert known_evidence.get("conversion_status") == "low conversion"
    assert "conversion_mechanism" not in known_evidence


# ---------------------------------------------------------------------------
# TEST 8: a strong evidence-backed hypothesis can still transition to diagnosis
# once traffic_vs_conversion is resolved (gate must not block diagnosis).
# ---------------------------------------------------------------------------

def test_diagnosis_still_reachable_once_discriminator_resolved():
    engine = make_engine(stabilizer_status="diagnosed")
    engine.diagnosis_stabilizer = FakeStabilizer(status="diagnosed")
    state = problem_state(
        known_facts={"website_traffic": "sufficient", "conversion": "low"},
        active_problem="conversion problem",
    )

    decision = engine.evaluate(state)

    assert decision.action == "diagnose"


# ---------------------------------------------------------------------------
# TEST 9: two engine instances (i.e. two sessions, given reset() runs
# between turns in the orchestrator) never share evidence.
# ---------------------------------------------------------------------------

def test_evidence_does_not_leak_between_sessions():
    engine_a = make_engine(selector_target=None)
    state_a = problem_state(known_facts={"website_traffic": "insufficient"}, active_problem="traffic problem")
    engine_a.evaluate(state_a)

    engine_b = make_engine(selector_target=None)
    state_b = problem_state(known_facts={}, active_problem="unrelated ai automation project")
    engine_b.evaluate(state_b)

    evidence_b = engine_b._known_evidence(state_b)
    assert "traffic_vs_conversion" not in evidence_b


def test_reset_clears_evidence_for_engine_reuse_across_sessions():
    engine = make_engine(selector_target=None)

    state_a = problem_state(
        known_facts={"website_traffic": "insufficient"},
        active_problem="traffic problem",
    )

    engine.evaluate(state_a)

    evidence_a = engine._known_evidence(state_a)

    # Low traffic is still valid evidence.
    assert evidence_a.get("traffic_level") == "low traffic"

    # But ambiguous low/insufficient traffic does not by itself resolve
    # the higher-level traffic-vs-conversion discriminator.
    assert "traffic_vs_conversion" not in evidence_a

    engine.reset()

    state_b = problem_state(
        known_facts={},
        active_problem="unrelated ai project",
    )

    engine.evaluate(state_b)

    evidence_b = engine._known_evidence(state_b)

    # Evidence from session A must not leak into session B.
    assert "traffic_level" not in evidence_b
    assert "traffic_vs_conversion" not in evidence_b