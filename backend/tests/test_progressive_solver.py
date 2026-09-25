"""Phase 2 progressive problem-solving engine tests."""

from pathlib import Path
import importlib.util
import sys


APP_DIR = Path(__file__).parents[1] / "app"
MODULE = APP_DIR / "progressive_solver.py"
PROBLEM_STATE_MODULE = APP_DIR / "problem_state.py"


def load_problem_state():
    spec = importlib.util.spec_from_file_location("problem_state", PROBLEM_STATE_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["problem_state"] = module
    spec.loader.exec_module(module)
    return module


def load_solver_module():
    # progressive_solver has a fallback import for direct test loading.
    # Register ProblemState first so the fallback can resolve it.
    load_problem_state()

    spec = importlib.util.spec_from_file_location("progressive_solver", MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["progressive_solver"] = module
    spec.loader.exec_module(module)
    return module


def test_traffic_problem_asks_for_conversion_discriminator():
    solver_module = load_solver_module()
    ps_module = sys.modules["problem_state"]

    state = ps_module.ProblemState(
        active_problem="website_traffic",
        known_facts={"problem": "not enough customers online"},
        unknowns=["traffic_level", "conversion_mechanism"],
        problems={
            "website_traffic": ps_module.Problem(
                key="website_traffic",
                label="Not enough customers online",
            )
        },
    )

    decision = solver_module.ProgressiveProblemSolver().analyze(state)

    assert decision.action == "ask"
    assert decision.target in {"traffic_level", "conversion_mechanism"}


def test_website_conversion_problem_requires_conversion_evidence():
    solver_module = load_solver_module()
    ps_module = sys.modules["problem_state"]

    state = ps_module.ProblemState(
        active_problem="website",
        known_facts={
            "website": "old",
            "conversion": "few people contact us",
        },
        unknowns=["conversion_mechanism", "current_state"],
        problems={
            "website": ps_module.Problem(
                key="website",
                label="Old website and few contacts",
            )
        },
    )

    decision = solver_module.ProgressiveProblemSolver().analyze(state)

    assert decision.action == "ask"
    assert decision.target in {"conversion_mechanism", "current_state"}


def test_strong_diagnosis_stops_question_loop():
    solver_module = load_solver_module()
    ps_module = sys.modules["problem_state"]

    state = ps_module.ProblemState(
        active_problem="website",
        known_facts={
            "conversion_mechanism": "visitors leave without contacting",
            "current_state": "old website",
        },
        unknowns=[],
        diagnosis="website conversion path is the likely bottleneck",
        diagnosis_confidence=0.9,
        problems={
            "website": ps_module.Problem(
                key="website",
                label="Website conversion problem",
            )
        },
    )

    decision = solver_module.ProgressiveProblemSolver().analyze(state)

    assert decision.action == "diagnose"
    assert decision.confidence >= 0.8


def test_unknown_problem_is_clarified():
    solver_module = load_solver_module()
    ps_module = sys.modules["problem_state"]

    state = ps_module.ProblemState()

    decision = solver_module.ProgressiveProblemSolver().analyze(state)

    assert decision.action == "clarify"
