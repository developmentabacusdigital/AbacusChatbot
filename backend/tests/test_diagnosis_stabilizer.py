from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


MODULE = (
    Path(__file__).parents[1]
    / "app"
    / "diagnosis_stabilizer.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location(
        "diagnosis_stabilizer",
        MODULE,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules["diagnosis_stabilizer"] = module

    spec.loader.exec_module(module)

    return module


def score(hypothesis, confidence):
    return SimpleNamespace(
        hypothesis=hypothesis,
        confidence=confidence,
    )


def test_strong_separated_hypothesis_is_diagnosed():
    module = load_module()

    decision = module.DiagnosisStabilizer().evaluate(
        [
            score("poor_conversion", 0.90),
            score("insufficient_traffic", 0.20),
        ]
    )

    assert decision.status == "diagnosed"
    assert decision.diagnosis == "poor_conversion"
    assert decision.confidence == 0.90


def test_high_confidence_is_not_enough_when_alternative_is_too_close():
    module = load_module()

    decision = module.DiagnosisStabilizer().evaluate(
        [
            score("poor_conversion", 0.82),
            score("insufficient_traffic", 0.75),
        ]
    )

    assert decision.status == "continue"
    assert decision.diagnosis is None


def test_missing_required_evidence_forces_question():
    module = load_module()

    decision = module.DiagnosisStabilizer().evaluate(
        [score("poor_conversion", 0.90)],
        required_evidence=["conversion_mechanism"],
        known_evidence={},
    )

    assert decision.status == "ask"
    assert decision.diagnosis is None
    assert decision.remaining_evidence == [
        "conversion_mechanism"
    ]


def test_known_required_evidence_allows_diagnosis():
    module = load_module()

    decision = module.DiagnosisStabilizer().evaluate(
        [
            score("poor_conversion", 0.90),
            score("insufficient_traffic", 0.20),
        ],
        required_evidence=["conversion_mechanism"],
        known_evidence={
            "conversion_mechanism":
                "Many visitors but few enquiries"
        },
    )

    assert decision.status == "diagnosed"


def test_empty_hypotheses_require_clarification():
    module = load_module()

    decision = module.DiagnosisStabilizer().evaluate([])

    assert decision.status == "clarify"
    assert decision.diagnosis is None
    assert decision.confidence == 0.0
