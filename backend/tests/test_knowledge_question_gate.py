"""
Regression tests for Abbie's company-knowledge control-plane gate.

These tests are intentionally deterministic and do not require the live RAG
provider. The provider/integration path is tested separately.
"""

from app.chat_orchestrator import ChatOrchestrator


def test_company_identity_and_overview_questions_are_knowledge_questions():
    questions = [
        "Who are you?",
        "Who is Abacus Digital?",
        "What is Abacus Digital?",
        "What does Abacus do?",
        "What does Abacus Digital do?",
        "What does your company do?",
        "Tell me about Abacus Digital.",
        "Tell me about your company.",
        "What kind of company is Abacus?",
        "How can Abacus help my business?",
        "What can Abacus Digital do?",
    ]

    for question in questions:
        assert ChatOrchestrator._looks_like_company_knowledge_question(question), question


def test_service_and_capability_questions_are_knowledge_questions():
    questions = [
        "What services do you offer?",
        "What services does Abacus Digital offer?",
        "Do you build websites?",
        "Can Abacus build a website?",
        "Do you provide AI services?",
        "What AI services do you provide?",
        "Do you offer cybersecurity?",
        "Do you do lead generation?",
        "Do you offer social media management?",
        "Can you build ecommerce websites?",
        "Do you provide software solutions?",
    ]

    for question in questions:
        assert ChatOrchestrator._looks_like_company_knowledge_question(question), question


def test_business_problem_statements_are_not_knowledge_questions():
    messages = [
        "I need a website.",
        "We need more customers online.",
        "Our website gets visitors but nobody contacts us.",
        "I want AI to improve customer support.",
        "We need a chatbot for our customers.",
        "Our website is old.",
        "We need help with lead generation.",
    ]

    for message in messages:
        assert not ChatOrchestrator._looks_like_company_knowledge_question(message), message


def test_legacy_service_question_helper_remains_compatible():
    assert ChatOrchestrator._looks_like_service_question("Who are you?")
    assert ChatOrchestrator._looks_like_service_question(
        "What does Abacus Digital do?"
    )
    assert ChatOrchestrator._looks_like_service_question(
        "What services do you offer?"
    )


def test_knowledge_question_cannot_become_progressive_discovery_owner():
    orchestrator = ChatOrchestrator()

    # Once the knowledge gate sets Intent.QUESTION, there is no progressive
    # discovery intent and therefore no progressive decision can take ownership.
    assert not orchestrator._progressive_discovery_intent(
        # Import lazily so the test remains readable and uses the project's enum.
        __import__("app.models", fromlist=["Intent"]).Intent.QUESTION
    )

    assert orchestrator._decide_turn_owner(
        progressive_intent=False,
        progressive_action=None,
        context_switch=False,
    ) == orchestrator.TURN_DOMAIN

