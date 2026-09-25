"""
Abacus Digital Chatbot - Phase 2 Discriminator Selector

Chooses the next diagnostic question based on information value.

This layer is deterministic. It does not ask an LLM to decide what to ask.
The LLM may later phrase the selected question naturally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Discriminator:
    key: str
    question: str
    evidence_target: str
    resolves: Tuple[str, ...]
    priority: int = 50


@dataclass(frozen=True)
class DiscriminatorDecision:
    target: Optional[str]
    question: Optional[str]
    reason: str
    information_gain: float
    candidates_considered: int


class DiscriminatorSelector:
    """
    Select the highest-value unanswered discriminator.

    Information gain is represented as a deterministic heuristic score:
        base priority
        + number of hypotheses it can separate
        - penalty if already answered
    """

    CATALOG: Tuple[Discriminator, ...] = (
        Discriminator(
            key="traffic_vs_conversion",
            question=(
                "When people visit your website, is the main problem that "
                "not enough people are reaching it, or that people visit but "
                "do not contact or enquire?"
            ),
            evidence_target="traffic_vs_conversion",
            resolves=("insufficient_traffic", "poor_conversion"),
            priority=100,
        ),
        Discriminator(
            key="conversion_mechanism",
            question=(
                "When people do visit, where does the journey usually break down: "
                "finding the right information, trusting the offer, or taking the next step?"
            ),
            evidence_target="conversion_mechanism",
            resolves=("poor_conversion",),
            priority=90,
        ),
        Discriminator(
            key="ai_audience",
            question=(
                "Would you want the AI mainly to interact with customers, "
                "or mainly help your internal team?"
            ),
            evidence_target="ai_audience",
            resolves=("customer_ai_use_case", "internal_ai_use_case"),
            priority=90,
        ),
        Discriminator(
            key="ai_process",
            question=(
                "What customer-facing task or interaction would you want AI "
                "to handle or improve?"
            ),
            evidence_target="ai_process",
            resolves=("customer_ai_use_case", "internal_ai_use_case"),
            priority=80,
        ),
        Discriminator(
            key="current_state",
            question=(
                "What do you have in place today, and what part of the "
                "current setup is causing the most friction?"
            ),
            evidence_target="current_state",
            resolves=("website_conversion_path",),
            priority=70,
        ),
        Discriminator(
            key="success_criteria",
            question=(
                "What measurable result would tell you that this problem "
                "has actually been solved?"
            ),
            evidence_target="success_criteria",
            resolves=("bounded_diagnosis",),
            priority=60,
        ),
    )

    def select(
        self,
        *,
        known_evidence: Dict[str, object],
        unresolved_hypotheses: Optional[List[str]] = None,
        preferred_targets: Optional[List[str]] = None,
    ) -> DiscriminatorDecision:
        known = {
            str(key)
            for key, value in known_evidence.items()
            if value not in (None, "", [], {})
        }

        unresolved = set(unresolved_hypotheses or [])
        preferred = set(preferred_targets or [])

        candidates = []
        for item in self.CATALOG:
            if item.evidence_target in known or item.key in known:
                continue

            overlap = len(unresolved.intersection(item.resolves))

            score = float(item.priority)
            score += overlap * 25.0

            if item.key in preferred or item.evidence_target in preferred:
                score += 30.0

            candidates.append((score, item, overlap))

        if not candidates:
            return DiscriminatorDecision(
                target=None,
                question=None,
                reason="No unanswered high-value discriminator remains.",
                information_gain=0.0,
                candidates_considered=0,
            )

        candidates.sort(key=lambda row: (row[0], row[1].priority), reverse=True)
        score, selected, overlap = candidates[0]

        reason = (
            f"Selected '{selected.key}' because it is unanswered and can "
            f"separate {overlap} currently unresolved hypothesis branch(es)."
        )

        return DiscriminatorDecision(
            target=selected.evidence_target,
            question=selected.question,
            reason=reason,
            information_gain=score,
            candidates_considered=len(candidates),
        )
