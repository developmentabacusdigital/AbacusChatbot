from app.problem_state import ProblemStateEngine
from app.progressive_decision_engine import ProgressiveDecisionEngine


def test_progressive_resume_diagnostic():
    state_engine = ProblemStateEngine()
    progressive_engine = ProgressiveDecisionEngine()

    messages = [
        "Our website gets visitors but very few people contact us.",
        "They usually leave because there is no clear call to action.",
        "Actually, I want to use AI to improve customer support.",
        "Customers should be able to ask questions and get help.",
        "Going back to the website, there's no clear contact path.",
    ]

    state = None

    for message in messages:
        if state is None:
            state = state_engine.initialize_from_existing_state(
                state=None,
                message=message,
            )
        else:
            state = state_engine.update_from_message(
                state,
                message,
            )

    print("\n" + "=" * 80)
    print("FINAL STATE")
    print("=" * 80)

    print("ACTIVE PROBLEM:", state.active_problem)

    conversion = state.problems.get("conversion")

    print("\nCONVERSION FACTS:")
    for key, value in conversion.facts.items():
        print(f"  {key}: {value}")

    print("\nCONVERSION UNKNOWNS:")
    for value in conversion.unknowns:
        print(f"  {value}")

    print("\nSTATE ENGINE NEXT QUESTION:")
    print(state_engine.next_question(state))

    print("\n" + "=" * 80)
    print("PROGRESSIVE ENGINE")
    print("=" * 80)

    decision = progressive_engine.evaluate(state)

    print("ACTION:", decision.action)
    print("TARGET:", decision.target)
    print("QUESTION:", decision.question)
    print("REASON:", decision.reason)
    print("HYPOTHESIS:", decision.hypothesis)
    print("CONFIDENCE:", decision.confidence)
    print("EVIDENCE NEEDED:", decision.evidence_needed)