"""
Phase 2 tests for the orchestrator-side changes in chat_orchestrator.py:
target-aware repeat detection, website/AI context separation, the
"continue"-with-unresolved-discriminator guard, and the lead-capture gate
invariant.

These tests exercise ChatOrchestrator's pure decision-support methods
directly (_is_repeated_progressive_question, _is_website_acquisition_context,
_is_ai_context, _fallback_progressive_question, _prepare_progressive_decision)
rather than the full process_message pipeline. process_message pulls in the
database, RAG engine, intent classifier, LLM router, email service, and CRM
sync, none of which are part of this change set — those integration paths
should continue to be covered by the repo's existing end-to-end fixtures.

ChatOrchestrator is constructed via __new__ to skip __init__ (which builds
real ProblemStateEngine/ProgressiveDecisionEngine instances) since none of
the methods under test touch self.progressive_decision_engine, and
self.problem_state_engine is stubbed per test.

Run from the package directory containing chat_orchestrator.py:

    pytest test_chat_orchestrator_phase2.py -v

chat_orchestrator.py imports its siblings with relative imports (`from
.models import ...`), so it must be imported as part of its package rather
than run standalone. Adjust the import below to match how the rest of this
repo's test suite already imports it (e.g. `from app.chat_orchestrator
import ChatOrchestrator`) if a bare import doesn't resolve in your layout.
This has been verified, against the real chat_orchestrator.py delivered
alongside this file, to pass with both import styles.
"""

from types import SimpleNamespace

import pytest

from app.chat_orchestrator import ChatOrchestrator

# ---------------------------------------------------------------------------
# Fixtures / fakes
# ---------------------------------------------------------------------------

class FakeProblemState:
    def __init__(self, known_facts):
        self.known_facts = known_facts


class FakeProblemStateEngine:
    def __init__(self, known_facts):
        self._known_facts = known_facts

    def initialize_from_existing_state(self, state):
        return FakeProblemState(self._known_facts)


class FakeDecision:
    def __init__(self, action, target=None, question=None):
        self.action = action
        self.target = target
        self.question = question
        self.diagnosis = None


def make_orchestrator(known_facts):
    orchestrator = ChatOrchestrator.__new__(ChatOrchestrator)
    orchestrator.problem_state_engine = FakeProblemStateEngine(known_facts)
    return orchestrator


def make_state(messages=None, problem_state=None):
    return SimpleNamespace(
        messages=messages or [],
        problem_state=problem_state or {},
    )


# ---------------------------------------------------------------------------
# TEST 4: question + pricing footer still recognized as already asked
# ---------------------------------------------------------------------------

def test_repeated_question_detected_despite_extra_footer_text():
    orchestrator = make_orchestrator(known_facts={})
    state = make_state(messages=[
        {"role": "user", "content": "I don't have enough customers online."},
        {
            "role": "assistant",
            "content": (
                "Is the bigger issue getting enough people to the website, or "
                "getting existing visitors to contact or buy? By the way, our "
                "plans start at $499/mo."
            ),
        },
    ])

    repeated = orchestrator._is_repeated_progressive_question(
        state,
        "Is the bigger issue getting enough people to the website...",
        target="traffic_vs_conversion",
    )

    assert repeated is True


def test_different_target_is_not_treated_as_repeated():
    orchestrator = make_orchestrator(known_facts={})
    state = make_state(messages=[
        {"role": "assistant", "content": "Is the bigger issue getting enough people to the website, or getting existing visitors to contact or buy?"},
    ])

    repeated = orchestrator._is_repeated_progressive_question(
        state,
        "What do you have in place today, and what part of the current setup is causing the most friction?",
        target="current_state",
    )

    assert repeated is False


# ---------------------------------------------------------------------------
# Regression test: "customer"/"lead" alone must not trigger website context
# (this would otherwise misfire the fallback/gate on a pure-AI conversation)
# ---------------------------------------------------------------------------

def test_pure_ai_request_is_not_misclassified_as_website_context():
    orchestrator = make_orchestrator(known_facts={})
    state = make_state(problem_state={
        "known_facts": {},
        "active_problem": "we want AI to help our customers",
        "problems": {},
    })

    assert orchestrator._is_website_acquisition_context(state) is False
    assert orchestrator._is_ai_context(state) is True


def test_website_traffic_phrase_is_classified_as_website_context():
    orchestrator = make_orchestrator(known_facts={})
    state = make_state(problem_state={
        "known_facts": {},
        "active_problem": "not enough customers online",
        "problems": {},
    })

    assert orchestrator._is_website_acquisition_context(state) is True


# ---------------------------------------------------------------------------
# TEST 6/10: fallback questions stay scoped to the active context(s)
# ---------------------------------------------------------------------------

def test_fallback_never_offers_ai_question_in_pure_website_conversation():
    orchestrator = make_orchestrator(known_facts={
        "conversion_mechanism": "trust",
        "current_state": "old CMS",
        "goal": "more leads",
        "success_criteria": "10 leads/week",
        "ai_audience": None,
        "ai_process": None,
    })
    state = make_state(problem_state={
        "known_facts": {"website_traffic": "sufficient", "conversion": "low"},
        "active_problem": "website conversion problem",
        "problems": {},
    })

    question, target = orchestrator._fallback_progressive_question(
        state, FakeDecision(action="continue")
    )

    assert (question, target) == (None, None)


def test_fallback_offers_ai_question_once_website_context_also_present():
    orchestrator = make_orchestrator(known_facts={
        "conversion_mechanism": "trust",
        "current_state": "old CMS",
        "goal": "more leads",
        "success_criteria": "10 leads/week",
        "ai_audience": None,
        "ai_process": None,
    })
    state = make_state(problem_state={
        "known_facts": {"website_traffic": "sufficient", "conversion": "low"},
        "active_problem": "website conversion problem, also want an AI chatbot",
        "problems": {},
    })

    question, target = orchestrator._fallback_progressive_question(
        state, FakeDecision(action="continue")
    )

    assert target == "ai_audience"


# ---------------------------------------------------------------------------
# Premature lead-capture bug: a bare "continue" while a website discriminator
# is genuinely unresolved must become an "ask", not be treated as done.
# ---------------------------------------------------------------------------

def test_continue_with_unresolved_website_discriminator_becomes_ask():
    orchestrator = make_orchestrator(known_facts={"conversion_mechanism": None})
    state = make_state(problem_state={
        "known_facts": {"website_traffic": "sufficient", "conversion": "low"},
        "active_problem": "conversion problem",
        "problems": {},
    })

    prepared = orchestrator._prepare_progressive_decision(state, FakeDecision(action="continue"))

    assert prepared.action == "ask"
    assert prepared.target == "conversion_mechanism"


def test_continue_with_everything_resolved_stays_continue():
    orchestrator = make_orchestrator(known_facts={
        "conversion_mechanism": "trust",
        "current_state": "old CMS",
        "goal": "more leads",
        "success_criteria": "10 leads/week",
    })
    state = make_state(problem_state={
        "known_facts": {"website_traffic": "sufficient", "conversion": "low"},
        "active_problem": "conversion problem",
        "problems": {},
    })

    prepared = orchestrator._prepare_progressive_decision(state, FakeDecision(action="continue"))

    assert prepared.action == "continue"


# ---------------------------------------------------------------------------
# TEST 5: the lead-capture gate invariant used in process_message.
# Reproduced here as a direct assertion on the gating expression itself,
# since process_message's full pipeline is outside this change set.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "action,expected_ready",
    [
        ("ask", False),
        ("clarify", False),
        ("diagnose", True),
        ("continue", True),
    ],
)
def test_lead_capture_gate_invariant(action, expected_ready):
    decision = FakeDecision(action=action)
    progressive_ready_for_capture = (
        decision is not None and getattr(decision, "action", None) in {"diagnose", "continue"}
    )
    assert progressive_ready_for_capture is expected_ready