from types import SimpleNamespace

from app.lead_capture_gate import LeadCaptureGate


def make_state(**overrides):
    data = {
        "qualification_data": {},
        "intake_data": {},
        "email_capture_asked": False,
        "email_capture_pending": False,
        "booking_email_pending": False,
        "booking_offered": False,
        "in_intake": False,
        "surface": "public",
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def make_problem(
    *,
    action="ask",
    confidence=0.0,
    diagnosis=None,
    active_problem="conversion",
    local_confidence=0.0,
    switches=None,
):
    active = SimpleNamespace(
        diagnosis_confidence=local_confidence,
        facts={},
        unknowns=[],
    )
    return SimpleNamespace(
        active_problem=active_problem,
        problems={active_problem: active} if active_problem else {},
        diagnosis=diagnosis,
        diagnosis_confidence=confidence,
        context_switches=switches or [],
        turn_count=4,
    )


def make_decision(action="ask", confidence=0.0, diagnosis=None):
    return SimpleNamespace(
        action=action,
        confidence=confidence,
        diagnosis=diagnosis,
    )


def test_vague_problem_does_not_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(action="ask"),
        progressive_decision=make_decision("ask"),
        intent="project_intake",
        message="I need help with my business",
    )
    assert decision.allowed is False


def test_progressive_question_blocks_capture_even_after_multiple_turns():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(action="ask"),
        progressive_decision=make_decision("ask"),
        intent="project_intake",
        message="Our website is old and we need more leads",
    )
    assert decision.allowed is False
    assert "needs evidence" in decision.reason


def test_continue_does_not_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(action="continue", confidence=0.7),
        progressive_decision=make_decision("continue", confidence=0.7),
        intent="project_intake",
        message="We want better results",
    )
    assert decision.allowed is False


def test_stable_diagnosis_allows_soft_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(
            action="diagnose",
            confidence=0.85,
            diagnosis="conversion bottleneck",
            local_confidence=0.85,
        ),
        progressive_decision=make_decision(
            "diagnose",
            confidence=0.85,
            diagnosis="conversion bottleneck",
        ),
        intent="project_intake",
        message="The contact path is the main issue.",
    )
    assert decision.allowed is True
    assert decision.mode == "diagnosis"


def test_low_confidence_diagnosis_does_not_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(
            action="diagnose",
            confidence=0.68,
            diagnosis="possible conversion issue",
            local_confidence=0.68,
        ),
        progressive_decision=make_decision(
            "diagnose",
            confidence=0.68,
            diagnosis="possible conversion issue",
        ),
        intent="project_intake",
        message="Maybe the contact path is the issue.",
    )
    assert decision.allowed is False


def test_explicit_engagement_allows_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(action="ask"),
        progressive_decision=make_decision("ask"),
        intent="general",
        message="I'd like to talk to someone about this.",
    )
    assert decision.allowed is True
    assert decision.mode == "explicit_engagement"


def test_generic_help_question_is_not_explicit_engagement():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(action="continue"),
        progressive_decision=make_decision("continue"),
        intent="question",
        message="How can you help with AI?",
    )
    assert decision.allowed is False


def test_context_switch_blocks_one_turn():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(),
        problem_state=make_problem(
            action="diagnose",
            confidence=0.9,
            diagnosis="conversion bottleneck",
            local_confidence=0.9,
            switches=[{"turn": 4, "from": "conversion", "to": "ai", "reason": "explicit_switch"}],
        ),
        progressive_decision=make_decision(
            "diagnose", confidence=0.9, diagnosis="conversion bottleneck"
        ),
        intent="project_intake",
        message="Actually, I want to use AI for customer support.",
    )
    assert decision.allowed is False


def test_existing_email_blocks_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(qualification_data={"email": "person@example.com"}),
        problem_state=make_problem(
            action="diagnose",
            confidence=0.9,
            diagnosis="conversion bottleneck",
            local_confidence=0.9,
        ),
        progressive_decision=make_decision(
            "diagnose", confidence=0.9, diagnosis="conversion bottleneck"
        ),
        intent="project_intake",
        message="We should improve the contact path.",
    )
    assert decision.allowed is False


def test_booking_path_blocks_soft_capture():
    gate = LeadCaptureGate()
    decision = gate.evaluate(
        state=make_state(booking_email_pending=True),
        problem_state=make_problem(action="diagnose", confidence=0.9, diagnosis="x"),
        progressive_decision=make_decision("diagnose", confidence=0.9, diagnosis="x"),
        intent="booking",
        message="I want to book a call.",
    )
    assert decision.allowed is False


def test_declined_or_already_started_capture_does_not_repeat():
    gate = LeadCaptureGate()
    state = make_state(email_capture_asked=True, email_capture_pending=False)
    decision = gate.evaluate(
        state=state,
        problem_state=make_problem(
            action="diagnose",
            confidence=0.9,
            diagnosis="conversion bottleneck",
            local_confidence=0.9,
        ),
        progressive_decision=make_decision(
            "diagnose", confidence=0.9, diagnosis="conversion bottleneck"
        ),
        intent="project_intake",
        message="Let's keep going.",
    )
    assert decision.allowed is False

