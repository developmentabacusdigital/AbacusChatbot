from app.turn_controller import TurnController


def test_safety_has_highest_priority():
    controller = TurnController()

    decision = controller.decide(
        unsafe=True,
        progressive_intent=True,
        progressive_action="ask",
    )

    assert decision.owner == controller.SAFETY


def test_mandatory_booking_email_beats_progressive_reasoning():
    controller = TurnController()

    decision = controller.decide(
        booking_email_pending=True,
        progressive_intent=True,
        progressive_action="ask",
    )

    assert decision.owner == controller.MANDATORY_STATE


def test_pending_email_capture_beats_progressive_reasoning():
    controller = TurnController()

    decision = controller.decide(
        email_capture_pending=True,
        progressive_intent=True,
        progressive_action="ask",
    )

    assert decision.owner == controller.MANDATORY_STATE


def test_explicit_action_beats_progressive_reasoning():
    controller = TurnController()

    decision = controller.decide(
        explicit_action="booking",
        progressive_intent=True,
        progressive_action="ask",
    )

    assert decision.owner == controller.EXPLICIT_ACTION


def test_progressive_reasoning_owns_discovery_turn():
    controller = TurnController()

    decision = controller.decide(
        progressive_intent=True,
        progressive_action="ask",
    )

    assert decision.owner == controller.PROGRESSIVE


def test_diagnosis_remains_progressive_owned():
    controller = TurnController()

    decision = controller.decide(
        progressive_intent=True,
        progressive_action="diagnose",
    )

    assert decision.owner == controller.PROGRESSIVE


def test_continue_remains_progressive_owned():
    controller = TurnController()

    decision = controller.decide(
        progressive_intent=True,
        progressive_action="continue",
    )

    assert decision.owner == controller.PROGRESSIVE


def test_normal_question_falls_to_domain_routing():
    controller = TurnController()

    decision = controller.decide(
        progressive_intent=False,
    )

    assert decision.owner == controller.DOMAIN


def test_progressive_signal_without_progressive_intent_does_not_take_control():
    controller = TurnController()

    decision = controller.decide(
        progressive_intent=False,
        progressive_action="ask",
    )

    assert decision.owner == controller.DOMAIN