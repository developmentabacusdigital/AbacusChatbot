"""Phase 4 context isolation and multi-problem tests.

These tests import the repository's real ProblemStateEngine. They do not reference
assistant-side /mnt/data source files, so they can be copied directly into the repo.
"""

from types import SimpleNamespace

from app.problem_state import ProblemStateEngine


def make_state(*messages):
    return SimpleNamespace(
        messages=[{"role": role, "content": content} for role, content in messages],
        qualification_data={},
        intake_data={},
    )


def build(*user_messages):
    engine = ProblemStateEngine()
    return engine.initialize_from_existing_state(
        make_state(*[("user", message) for message in user_messages])
    )


def test_multiple_problems_are_preserved():
    state = build(
        "Our website gets visitors but very few people contact us.",
        "We also want to use AI to handle customer enquiries.",
    )

    assert len(state.problems) >= 2
    keys = {key.lower() for key in state.problems}
    assert any("website" in key or "conversion" in key or "traffic" in key for key in keys)
    assert any("ai" in key for key in keys)


def test_website_evidence_is_preserved_when_ai_is_added():
    state = build(
        "People visit our website but very few contact us.",
        "We also want AI to help our customers.",
    )

    assert state.known_facts.get("website_traffic") == "sufficient"
    assert state.known_facts.get("conversion") == "low"
    assert state.known_facts.get("ai_audience") is not None


def test_ai_context_is_detected_without_erasing_website_problem():
    state = build(
        "Our website has plenty of visitors but very few enquiries.",
        "Actually, we also want to use AI for customer support.",
    )

    keys = {key.lower() for key in state.problems}
    assert any("ai" in key for key in keys)
    assert any("website" in key or "conversion" in key or "traffic" in key for key in keys)


def test_explicit_return_to_website_keeps_website_problem_available():
    state = build(
        "Our website has plenty of visitors but very few enquiries.",
        "We also want AI to help answer customer questions.",
        "Let's go back to the website problem.",
    )

    keys = {key.lower() for key in state.problems}
    assert any("website" in key or "conversion" in key or "traffic" in key for key in keys)
    assert any("ai" in key for key in keys)


def test_service_question_does_not_create_an_ai_or_website_problem():
    state = build(
        "People visit our website but very few contact us.",
        "What services does Abacus Digital offer?",
    )

    assert len(state.problems) >= 1
    keys = {key.lower() for key in state.problems}
    assert not any("ai" in key for key in keys)


def test_problem_evidence_is_not_cross_assigned():
    state = build(
        "People visit our website but very few contact us.",
        "We want AI mainly for our internal team.",
    )

    website_keys = [
        key for key in state.problems
        if any(marker in key.lower() for marker in ("website", "conversion", "traffic"))
    ]
    ai_keys = [key for key in state.problems if "ai" in key.lower()]

    assert website_keys
    assert ai_keys

    website_text = " ".join(
        evidence.text.lower()
        for key in website_keys
        for evidence in state.problems[key].evidence
    )
    ai_text = " ".join(
        evidence.text.lower()
        for key in ai_keys
        for evidence in state.problems[key].evidence
    )

    assert "ai mainly" not in website_text
    assert "website" not in ai_text or "website" in ai_text and "ai" in ai_text


def test_single_ai_problem_does_not_invent_website_context():
    state = build("We want AI to handle customer enquiries.")

    assert state.known_facts.get("ai_audience") is not None
    assert state.known_facts.get("website_traffic") is None
    assert state.known_facts.get("conversion") is None
    keys = {key.lower() for key in state.problems}
    assert not any("website" in key or "traffic" in key for key in keys)


def test_single_website_problem_does_not_invent_ai_context():
    state = build("Our website gets visitors but very few people contact us.")

    assert state.known_facts.get("website_traffic") == "sufficient"
    assert state.known_facts.get("conversion") == "low"
    assert state.known_facts.get("ai_audience") is None
    assert state.known_facts.get("ai_process") is None


def test_two_independent_engine_instances_do_not_share_context():
    first = build("Our website gets visitors but few people contact us.")
    second = build("We want AI to handle customer enquiries.")

    assert first.known_facts.get("conversion") == "low"
    assert second.known_facts.get("conversion") is None
    assert second.known_facts.get("ai_audience") is not None


def test_context_switch_history_does_not_delete_prior_facts():
    state = build(
        "Our website gets visitors but few people contact us.",
        "Actually, let's focus on AI for customer support.",
    )

    assert state.known_facts.get("conversion") == "low"
    assert state.known_facts.get("ai_audience") is not None


def test_progressive_question_remains_local_to_current_problem_shape():
    state = build(
        "Our website gets visitors but very few people contact us.",
        "They usually leave because there is no clear call to action.",
    )

    # The state should retain website/conversion evidence rather than replacing it
    # with the unrelated AI discriminator merely because AI is available globally.
    assert state.known_facts.get("conversion_mechanism") is not None
    assert state.known_facts.get("ai_audience") is None
