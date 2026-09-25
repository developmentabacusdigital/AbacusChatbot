"""Behavioral tests for Phase 2 Discriminator Selector.

The module is loaded through importlib, so it must be registered in
sys.modules before dataclasses processes postponed annotations.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE = Path(__file__).parents[1] / "app" / "discriminator_selector.py"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "discriminator_selector",
        MODULE,
    )
    module = importlib.util.module_from_spec(spec)

    # Required when the module uses `from __future__ import annotations`
    # together with dataclasses and is loaded via importlib.
    sys.modules["discriminator_selector"] = module

    spec.loader.exec_module(module)
    return module


def test_traffic_conversion_discriminator_has_priority_when_both_hypotheses_unresolved():
    module = load_module()
    selector = module.DiscriminatorSelector()

    decision = selector.select(
        known_evidence={},
        unresolved_hypotheses=["insufficient_traffic", "poor_conversion"],
    )

    assert decision.target == "traffic_vs_conversion"
    assert decision.information_gain > 100
    assert decision.candidates_considered > 1


def test_answered_discriminator_is_not_repeated():
    module = load_module()
    selector = module.DiscriminatorSelector()

    decision = selector.select(
        known_evidence={
            "conversion_mechanism": "Many visitors, few enquiries"
        },
        unresolved_hypotheses=["poor_conversion"],
    )

    assert decision.target != "conversion_mechanism"


def test_preferred_target_can_override_lower_priority_generic_question():
    module = load_module()
    selector = module.DiscriminatorSelector()

    decision = selector.select(
        known_evidence={},
        unresolved_hypotheses=[],
        preferred_targets=["ai_audience"],
    )

    assert decision.target == "ai_audience"


def test_ai_branch_prefers_audience_before_process_when_audience_is_missing():
    module = load_module()
    selector = module.DiscriminatorSelector()

    decision = selector.select(
        known_evidence={},
        unresolved_hypotheses=[
            "customer_ai_use_case",
            "internal_ai_use_case",
        ],
    )

    assert decision.target == "ai_audience"


def test_no_candidates_returns_stop_decision():
    module = load_module()
    selector = module.DiscriminatorSelector()

    known = {
        "traffic_vs_conversion": "answered",
        "conversion_mechanism": "answered",
        "ai_audience": "answered",
        "ai_process": "answered",
        "current_state": "answered",
        "success_criteria": "answered",
    }

    decision = selector.select(known_evidence=known)

    assert decision.target is None
    assert decision.question is None
    assert decision.information_gain == 0.0
